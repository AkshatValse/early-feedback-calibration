#!/usr/bin/env python
"""Phase 3 real-data driver (docs/phase_plan.md tasks 3.4-3.5): (symbol x horizon x level x base x calibrator)
through the validation year with a warm start through train.

For every panel (symbol, horizon H, level, base model + seed found in the ``--bases`` parquets) the bars of
``bars_train`` then ``bars_val`` are walked in order (``observe_bar`` for every bar, ``issue`` at every origin with a
finite base bound), once per calibrator configuration of configs/run_calibrators.yaml and once per configuration of
the baselines AcMCP, MPI and MACP (evf.acmcp), the rolling empirical quantile calibrator and the raw base bound, and every cell is scored on the validation origins with finite
features (``in_eval``). The library is ``src/evf/real_runner.py`` (read its module docstring for the information
timing, the event sets and the metric definitions).

Reads ONLY data/processed/{train,val,bars_train,bars_val}.parquet and the given base-prediction parquets (every path
through ``evf.sealed.assert_not_sealed``; nothing under data/processed/test is opened).

Outputs under --out/<run_id>/ (run_id = run_calibrators_<UTC stamp>_seed<seed>[_quick], never overwritten):
  forecasts.parquet      per-forecast rows (columns FC_COLUMNS: cell keys + the evf.metrics.forecast_table columns +
                         partial / miss_known / regime / in_eval / bar_id / close_time) of the stored cells
                         (store.forecasts: all | headline | none), validation origins only by default
  summary.csv            one row per cell: exceedance, |exc - alpha|, GPL quantile score (log, raw), mean log width,
                         D1, D3, D4, D5 (shared block bootstrap), D6' (excess width over the hindsight-optimal constant
                         offset per RV tercile), D8, D9, lead-time quantiles, the H1 block for every event set
                         (ex-post k = 2, 3 via evf.metrics.shift_events; forward-24h k = 4, 3, ADR-005) with the
                         event-level paired bootstrap vs delayed/none and vs the arm's use_early = False twin
                         (n_up_events beside every CI), time-to-recover (one-sided, tol 1/24), Lemma 1 with B and C
                         post hoc
  events.parquet         per-event paired excess misses (arm, delayed/none reference, twin) behind the H1 columns
  h1_pooled.csv          cluster-level pooled H1 (both symbols; events of either asset within 864 bars = 1 cluster,
                         ADR-005), the same resampled clusters for every arm
  selection.csv, selection_overall.csv, selection_consistency.csv, selection.md
                         the pre-registered validation criterion (scripts/select_rule.py) per family, per
                         (symbol, base, K, level, base seed), OFF-line oracle-free; baselines enter with the same budget
  feasibility.csv        D2 for every (horizon, level, window offset, tau)
  hindsight_offsets.csv  D6' reference offsets per panel and RV tercile
  panels.csv             per-panel counts (origins, eval rows, events), baseline scorecaster mode and timings
  meta.json              git SHA, config, base run ids and hashes, seeds, versions, wall time, profiling, identity checks

Usage:
    .venv/bin/python scripts/run_calibrators.py --config configs/run_calibrators.yaml --data data/processed \
        --bases results/fit_bases_<...>/base_preds.parquet results/tcn_<...>/base_predictions.parquet \
        --out results [--workers 2] [--quick] [--profile full] [--seed 0]
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")            # one thread per process: at most --workers cores are used

import argparse
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evf.real_runner as RR
import evf.sim_runner as R

SCRIPT_NAME = "run_calibrators"
_STATE: dict = {}


def make_run_dir(out: Path, seed: int, quick: bool) -> Path:
    """results/run_calibrators_<UTC stamp>_seed<seed>[_quick] (a numeric suffix on a same-second collision; an
    existing directory is never reused or overwritten)."""
    import datetime as dt

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    base = f"{SCRIPT_NAME}_{dt.datetime.now(dt.UTC).strftime('%Y%m%dT%H%M%SZ')}_seed{seed}{'_quick' if quick else ''}"
    for i in range(1000):
        run_dir = out / (base if i == 0 else f"{base}_{i}")
        try:
            run_dir.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return run_dir
    raise RuntimeError(f"could not create a fresh run directory under {out}")


# ---------------------------------------------------------------------------------------------- worker
def _init_worker(cfg: dict, data_dir: str, base_config: str, bases: list[str], symbols: list[str]) -> None:
    _STATE["cfg"] = cfg
    _STATE["data"] = RR.load_real_data(data_dir, base_config, symbols, cfg["horizons"])
    _STATE["runs"] = RR.load_base_runs(bases)
    _STATE["specs"] = RR.calibrator_specs(cfg)
    _STATE["bspecs"] = [] if cfg.get("baselines_disabled") else RR.baseline_specs(cfg)
    _STATE["events"] = {}


def _run_job(job: tuple) -> dict:
    return RR.run_panel(job, _STATE["data"], _STATE["runs"], _STATE["cfg"], _STATE["specs"], _STATE["bspecs"],
                        _STATE["events"])


# ------------------------------------------------------------------------------------------ selection
def select_baselines(df: pd.DataFrame, tol: float, excess_col: str, SR) -> pd.DataFrame:
    """The criterion of ``select_rule`` for the baseline families (their rows cannot go through
    ``select_rule.select_within_family``, whose label is a ``CalibratorSpec``): per (family = arm, seed, symbol, base,
    K, level) the configuration with the smallest mean log quantile score among those with |exc - alpha| <= tol; ties
    by ``excess_col`` then by the configuration columns."""
    rows = []
    for (arm, seed, sym, base, K, level), g in df.groupby(["arm", "seed"] + SR.CELL_KEYS, sort=True):
        alpha = float(g["alpha"].iloc[0])
        order = ["lr", "ki_scale", "gamma", "window"]

        def pick(frame):
            dev = (frame["exceedance"] - alpha).abs()
            feas = frame[(dev <= tol + 1e-12) & np.isfinite(frame[SR.SCORE_COL].to_numpy(dtype=float))]
            if feas.empty:
                return None, False
            best = float(feas[SR.SCORE_COL].min())
            tied = feas[feas[SR.SCORE_COL] <= best + SR.SCORE_TIE_TOL]
            tied = tied.sort_values([excess_col] + [c for c in order if c in tied.columns], kind="stable",
                                    na_position="last")
            return tied.iloc[0], len(tied) > 1

        win, tie = pick(g)
        dev = (g["exceedance"] - alpha).abs()
        row = {"arm": arm, "seed": int(seed), "family": sym, "base": base, "K": int(K), "level": float(level),
               "alpha": alpha, "n_candidates": len(g), "n_feasible": int(((dev <= tol + 1e-12)
                                                                           & np.isfinite(g[SR.SCORE_COL])).sum()),
               "feasible": win is not None, "tie_broken": bool(tie)}
        if win is not None:
            spec = RR.BaselineSpec(str(win["arm"]), lr=float(win["lr"]) if np.isfinite(win["lr"]) else 0.1,
                                   ki_scale=float(win["ki_scale"]) if np.isfinite(win["ki_scale"]) else 1.0,
                                   gamma=float(win["gamma"]) if np.isfinite(win["gamma"]) else 0.005,
                                   window=int(win["window"]) if "window" in win and np.isfinite(win["window"]) else 0)
            row.update({c: win[c] for c in SR.CONFIG_COLS if c in win})
            row.update({"label": spec.label, "score": float(win[SR.SCORE_COL]), "exceedance": float(win["exceedance"]),
                        "abs_dev": float(abs(win["exceedance"] - alpha)),
                        "excess": float(win[excess_col]) if np.isfinite(win[excess_col]) else np.nan,
                        "mean_log_width": float(win["mean_log_width"])})
        else:
            closest = g.loc[dev.idxmin()]
            row.update({c: np.nan for c in SR.CONFIG_COLS})
            row.update({"label": "", "score": np.nan, "exceedance": np.nan, "abs_dev": np.nan, "excess": np.nan,
                        "mean_log_width": np.nan, "fallback_label": closest["cell"],
                        "fallback_abs_dev": float(abs(closest["exceedance"] - alpha))})
        rows.append(row)
    return pd.DataFrame(rows)


def run_selection(summary: pd.DataFrame, bakeoff: dict, tol: float) -> dict:
    """``select_rule.run_selection`` on the calibrator families plus the same criterion on the baseline families
    (same budget per family), then the overall winner per (seed, symbol, base, K, level) over ALL families."""
    import select_rule as SR

    cal = summary[summary["kind"] == RR.CALIBRATOR]
    res = SR.run_selection(cal, bakeoff, tol)
    excess_col = res["excess_col"]
    bl = summary[(summary["kind"] == RR.BASELINE) & summary["arm"].isin(RR.TUNED_BASELINES)]   # raw base: no contestant
    bw = select_baselines(bl, tol, excess_col, SR) if len(bl) else pd.DataFrame()
    winners = pd.concat([res["winners"], bw], ignore_index=True, sort=False) if len(bw) else res["winners"]
    overall = SR.select_overall(winners) if len(winners) else pd.DataFrame()
    cons = SR.consistency(overall) if len(overall) else pd.DataFrame()
    return {"winners": winners, "overall": overall, "consistency": cons, "excess_col": excess_col,
            "candidates": res["candidates"], "SR": SR}


# ----------------------------------------------------------------------------------------------- main
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "run_calibrators.yaml")
    p.add_argument("--base-config", type=Path, default=ROOT / "configs" / "base.yaml")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    p.add_argument("--bases", type=Path, nargs="+", required=True,
                   help="base-prediction parquets (fit_bases base_preds.parquet, train_tcn base_predictions.parquet)")
    p.add_argument("--out", type=Path, default=ROOT / "results")
    p.add_argument("--workers", type=int, default=1, help="processes (the brief allows at most 2)")
    p.add_argument("--seed", type=int, default=None, help="bootstrap seed (default: config seed)")
    p.add_argument("--quick", action="store_true", help="one symbol, H=72, level 0.90, eta 0.02, ~2000 val origins")
    p.add_argument("--profile", default=None, help="config profile, e.g. 'full' (the full Phase 2 grid)")
    p.add_argument("--symbols", nargs="+", default=None)
    p.add_argument("--horizons", nargs="+", type=int, default=None)
    p.add_argument("--levels", nargs="+", type=float, default=None)
    p.add_argument("--models", nargs="+", default=None, help="restrict to these base models (ewma qhar tcn)")
    p.add_argument("--no-baselines", action="store_true", help="skip AcMCP / MPI / MACP")
    return p.parse_args(argv)


def build_jobs(cfg: dict, runs: RR.BaseRuns, models: list[str] | None) -> list[tuple]:
    jobs = []
    for sym, H, lvl in itertools.product(cfg["symbols"], cfg["horizons"], cfg["levels"]):
        for model, seed in runs.keys:
            if models and model not in models:
                continue
            p = runs.preds
            has = ((p["model"] == model) & (p["seed"] == seed) & (p["symbol"] == sym) & (p["horizon"] == H)
                   & np.isclose(p["level"], lvl)).any()
            if has:
                jobs.append((sym, int(H), float(lvl), model, int(seed)))
    return jobs


def _compact_table(df: pd.DataFrame, primary: str) -> str:
    cols = ["symbol", "horizon", "level", "base", "seed", "arm", "eta", "window", "n_eval", "exceedance", "abs_dev",
            "mean_log_width", "quantile_score_log", "quantile_score_raw", "excess_mean", "excess_diff_vs_none",
            "excess_diff_lo", "excess_diff_hi", "n_up_events", "excess_diff_vs_off", "recover_median", "lemma_ok"]
    cols = [c for c in cols if c in df.columns]
    view = df[cols].copy()
    cfgc = [c for c in ("lr", "ki_scale", "gamma") if c in df.columns]
    if cfgc:
        view["cfg"] = df[cfgc].apply(lambda r: ",".join(f"{k}={v:g}" for k, v in r.items() if np.isfinite(v)), axis=1)
    return view.to_string(index=False, float_format=lambda v: f"{v:.4f}")


def _headline_rows(summary: pd.DataFrame, cfg: dict, max_rows: int = 80) -> pd.DataFrame:
    """The rows printed at the end: everything for a small run, else the stored `headline` configurations."""
    if len(summary) <= max_rows:
        return summary
    head, hb = cfg["store"].get("headline", {}), cfg["store"].get("headline_baselines", {})
    keep = np.zeros(len(summary), dtype=bool)
    for i, r in enumerate(summary.itertuples(index=False)):
        if r.kind == RR.CALIBRATOR:
            keep[i] = R.in_subset(R.spec_from_row(r._asdict()), head)
        else:
            keep[i] = RR._baseline_in_headline(RR.BaselineSpec(
                r.arm, lr=r.lr if np.isfinite(r.lr) else 0.1, ki_scale=r.ki_scale if np.isfinite(r.ki_scale) else 1.0,
                gamma=r.gamma if np.isfinite(r.gamma) else 0.005, window=int(r.window) if r.arm == "rolling" else 0), hb)
    return summary[keep]


def main(argv=None) -> int:
    import datetime as dt
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    args = parse_args(argv)
    t_start = time.perf_counter()
    cfg = RR.load_config(args.config, quick=args.quick, profile=args.profile)
    if args.symbols:
        cfg["symbols"] = list(args.symbols)
    if args.horizons:
        cfg["horizons"] = [int(h) for h in args.horizons]
    if args.levels:
        cfg["levels"] = [float(v) for v in args.levels]
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    sizes = RR.validate_config(cfg)
    seed = int(cfg.get("seed", 0))
    workers = max(int(args.workers), 1)
    if workers > 2:
        print("warning: the compute brief allows at most 2 processes; capping --workers at 2")
        workers = 2

    runs = RR.load_base_runs(args.bases)
    jobs = build_jobs(cfg, runs, args.models)
    if not jobs:
        print("no panels: no base predictions for the requested symbols / horizons / levels / models")
        return 2
    specs = RR.calibrator_specs(cfg)
    bspecs = [] if args.no_baselines else RR.baseline_specs(cfg)
    if args.no_baselines:
        cfg["baselines_disabled"] = True

    run_dir = make_run_dir(args.out, seed, args.quick)
    print(f"run dir: {run_dir}")
    print(f"panels: {len(jobs)}  calibrator configs: {len(specs)}  baseline configs: {len(bspecs)}  workers: {workers}")
    print(f"family sizes (bake-off budget {cfg['bakeoff']['budget']}): {sizes}")

    t_load = time.perf_counter()
    cfg_run = dict(cfg)
    data0 = RR.load_real_data(args.data, args.base_config, cfg["symbols"], cfg["horizons"])   # provenance + label check
    fc_path = run_dir / "forecasts.parquet"
    writer = None
    schema = None
    summary_rows: list[dict] = []
    panels, feas, hind, ev_frames = [], [], [], []
    twin_counts = {"k0_onoff": 0, "k0_integrator": 0, "none_off": 0}
    twin_failures: dict[str, list[str]] = {"k0_onoff": [], "k0_integrator": [], "none_off": []}
    prof_total: dict[str, float] = {}
    n_fc_rows = 0

    def absorb(res: dict, i: int) -> None:
        nonlocal writer, schema, n_fc_rows
        summary_rows.extend(res["summary"])
        panels.append({**res["panel"], "seconds": res["seconds"], **{f"prof_{k}": v for k, v in res["profile"].items()}})
        feas.extend(res["feasibility"])
        hind.append(res["hindsight"])
        if res["events"] is not None:
            ev_frames.append(res["events"])
        for k, v in res["twin_counts"].items():
            twin_counts[k] += v
        for k, v in res["twin_failures"].items():
            twin_failures[k].extend(v)
        for k, v in res["profile"].items():
            if isinstance(v, (int, float)) and k != "seconds_per_run":
                prof_total[k] = prof_total.get(k, 0.0) + float(v)
        for fr in res["frames"]:
            fr["close_time"] = pd.to_datetime(fr["close_time"], utc=True)
            tbl = pa.Table.from_pandas(fr, preserve_index=False) if schema is None else \
                pa.Table.from_pandas(fr, schema=schema, preserve_index=False)
            if writer is None:
                schema = tbl.schema
                writer = pq.ParquetWriter(fc_path, schema, compression="zstd")
            writer.write_table(tbl)
            n_fc_rows += len(fr)
        s, H, lvl, model, sd = res["job"]
        print(f"[{i + 1}/{len(jobs)}] {s} H={H} L={lvl:g} {model}-s{sd}: {len(res['summary'])} cells, "
              f"{res['panel']['n_eval']} eval origins, {res['seconds']:.1f}s", flush=True)

    if workers == 1:
        _init_worker(cfg_run, str(args.data), str(args.base_config), [str(p) for p in args.bases], cfg["symbols"])
        for i, job in enumerate(jobs):
            absorb(_run_job(job), i)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(cfg_run, str(args.data), str(args.base_config),
                                           [str(p) for p in args.bases], cfg["symbols"])) as ex:
            for i, res in enumerate(ex.map(_run_job, jobs)):
                absorb(res, i)
    if writer is not None:
        writer.close()

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(run_dir / "summary.csv", index=False)
    pdf = pd.DataFrame(panels)
    for col in ("quick_limits", "n_complete_events", "n_events_up", "baselines"):
        if col in pdf.columns:
            pdf[col] = pdf[col].map(lambda v: json.dumps(v, default=str, sort_keys=True))
    pdf.to_csv(run_dir / "panels.csv", index=False)
    pd.DataFrame(feas).drop_duplicates().to_csv(run_dir / "feasibility.csv", index=False)
    pd.concat(hind, ignore_index=True).to_csv(run_dir / "hindsight_offsets.csv", index=False)
    events = pd.concat(ev_frames, ignore_index=True) if ev_frames else None
    if events is not None:
        events.to_parquet(run_dir / "events.parquet", index=False)
    boot = cfg["metrics"]["bootstrap"]
    pooled = RR.pooled_cluster_h1(events, int(cfg["events"]["min_separation_bars"]), int(boot["n_boot"]),
                                  float(boot["ci_level"]), seed, int(cfg["metrics"].get("min_events_for_ci", 5)))
    pooled.to_csv(run_dir / "h1_pooled.csv", index=False)

    tol = float(cfg["bakeoff"].get("coverage_tol", 0.01))
    sel = run_selection(summary, cfg["bakeoff"], tol)
    SR = sel["SR"]
    sel["winners"].to_csv(run_dir / "selection.csv", index=False)
    sel["overall"].to_csv(run_dir / "selection_overall.csv", index=False)
    sel["consistency"].to_csv(run_dir / "selection_consistency.csv", index=False)
    md = ""
    if len(sel["winners"]) and len(sel["overall"]):
        md = SR.markdown_report(sel["winners"], sel["overall"], sel["consistency"], cfg["bakeoff"], tol,
                                sel["excess_col"], run_dir.name)
    (run_dir / "selection.md").write_text(md + "\n")

    n_twin_fail = sum(len(v) for v in twin_failures.values())
    lem = summary[summary["kind"] == RR.CALIBRATOR]
    lemma_bad = lem[~lem["lemma_ok"].astype(bool)]['cell'].tolist() if "lemma_ok" in lem.columns else []
    wall = time.perf_counter() - t_start
    meta = R.base_meta(ROOT, run_dir, seed, cfg, sys.argv)
    import re
    import scipy
    import pyarrow
    meta.update({
        "started_utc": (re.search(r"_(\d{8}T\d{6}Z)_", run_dir.name) or [None, ""])[1],
        "versions": {"python": meta["python"].split()[0], "numpy": meta["numpy"], "pandas": meta["pandas"],
                     "scipy": scipy.__version__, "pyarrow": pyarrow.__version__, "platform": meta["platform"]},
        "script": SCRIPT_NAME, "quick": bool(args.quick), "profile": args.profile, "workers": workers,
        "wall_seconds": round(wall, 3), "load_seconds": round(t_load - t_start, 3),
        "config_path": str(args.config), "base_config": str(args.base_config),
        "bases": runs.sources, "base_keys": [list(k) for k in runs.keys], "panels": [list(j) for j in jobs],
        "data": {"paths": data0.paths if data0 else {}, "sha256": data0.sha256 if data0 else {},
                 "label_check_max_rel_dev": data0.label_check if data0 else {}},
        "sealed_test_read": False,
        "n_calibrator_configs": len(specs), "n_baseline_configs": len(bspecs), "family_sizes": sizes,
        "n_cells": int(len(summary)), "n_forecast_rows_stored": int(n_fc_rows),
        "identity_checks": {"counts": twin_counts, "failures": twin_failures, "n_failures": n_twin_fail},
        "lemma1": {"n_cells_checked": int(len(lem)), "n_failures": len(lemma_bad), "failed_cells": lemma_bad[:50]},
        "profile_seconds": prof_total,
        "selection": {"coverage_tol": tol, "excess_col": sel["excess_col"], "n_winner_rows": int(len(sel["winners"]))},
        "outputs": sorted(p.name for p in run_dir.iterdir()),
    })
    R.write_meta(run_dir, meta)

    prim = cfg["events"]["primary"]
    print("\n" + _compact_table(_headline_rows(summary, cfg), prim))
    print(f"\nidentity checks: {twin_counts}; failures: {n_twin_fail}")
    print(f"profile (s, summed over panels): { {k: round(v, 1) for k, v in prof_total.items()} }")
    print(f"wall time {wall:.1f}s; run dir {run_dir}")
    print(f"Lemma 1 (B and C post hoc) failures: {len(lemma_bad)} of {len(lem)} calibrator cells")
    if lemma_bad:
        print("LEMMA 1 FAILURES:", lemma_bad[:10])
    if n_twin_fail or lemma_bad:
        for k, v in twin_failures.items():
            for line in v[:10]:
                print(f"IDENTITY FAILURE [{k}]: {line}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
