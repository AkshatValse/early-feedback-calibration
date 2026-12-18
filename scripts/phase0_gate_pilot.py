#!/usr/bin/env python
"""Phase 0 gate pilot: turn the over-widening predictions of docs/phase0_review.md section 3
(M1, M3, M4, M5) into measurements on a synthetic regime path.

Data-generating process: 5-minute squared returns x_k = sigma_k^2 * t_5^2 with calm stretches,
1-3 day x4 bursts, a long calm stretch, isolated single-bar spikes (M4's "single event"), and a
40-day x4 plateau followed by a step down. The base forecaster is a deliberately misspecified
constant log bound log(H * sigma2_calm * base_mult). Calibrators are those of
src/evf/calibration.py, run unchanged.

Outputs (all under --out/<run_id>/): meta.json (config, seed, git SHA, versions, command line),
summary.csv (one row per calibrator run), events.csv (one row per run x regime event),
forecasts.parquet (per-forecast outputs for every run), regime_events.csv and regime_segments.csv
(the simulated path), summary.txt (the printed tables).

Usage:
    .venv/bin/python scripts/phase0_gate_pilot.py --seed 0 --out results/phase0_gate_pilot
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import math
import platform
import subprocess
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evf.calibration import run_series  # noqa: E402

CONFIG: dict[str, Any] = {
    "stride": 12,                  # hourly origins on 5-minute bars
    "horizon": 72,                 # 6h -> K = ceil(72/12) - 1 = 5
    "bars_per_day": 288,
    "sigma2_calm": 1e-6,
    "t_dof": 5,
    "base_mult": 1.5,              # base log bound = log(H * sigma2_calm * base_mult), constant, misspecified
    "burnin_days": 30,             # excluded from every metric
    "n_bursts": 20,                # two blocks of n_bursts // 2
    "burst_mult": 4.0,
    "burst_days_choices": [1.0, 1.5, 2.0, 2.5, 3.0],
    "gap_days_range": [35, 55],    # calm gap before each burst, inclusive
    "long_calm_days": 600,
    "long_calm_skip_days": 100,    # 'long_calm' label = long calm stretch after this many days
    "spike_stretch_days": 120,
    "n_spikes": 4,
    "spike_x_over_base": 5.0,      # single-bar x = 5 * H * sigma2_calm * base_mult (> any calibrated calm bound)
    "pre_plateau_calm_days": 40,
    "plateau_days": 40,
    "plateau_mult": 4.0,
    "post_plateau_calm_days": 200,
    "min_bars": 600_000,
    "L": 72,                       # post-event window, in origins
    "alphas": [0.10, 0.05],
    "etas": [0.01, 0.05],
    "windows": [24, 72],
    "kappa": 2.0,
    "tau": 0.0,
    "cmax": 0.5,
    "oracle_mc_samples": 200_000,
}

LABELS = ["calm", "long_calm", "post_up", "post_down", "post_spike", "elevated_steady", "pre_event"]


# --------------------------------------------------------------------------------------- DGP
def build_regime_path(cfg: dict[str, Any], rng: np.random.Generator
                      ) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (sigma2 per bar, events, segments). Event 'bar' is the first bar with the new sigma2."""
    bpd = int(cfg["bars_per_day"])
    segs: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []

    def seg(kind: str, mult: float, days: float | None = None, n_bars: int | None = None) -> tuple[int, int]:
        n = int(round(days * bpd)) if n_bars is None else int(n_bars)
        start = sum(s["n_bars"] for s in segs)
        segs.append({"kind": kind, "days": n / bpd, "mult": mult, "start_bar": start, "n_bars": n})
        return start, n

    def burst_block(n_events: int, group: str) -> None:
        lo, hi = cfg["gap_days_range"]
        for _ in range(n_events):
            seg("calm", 1.0, days=float(rng.integers(lo, hi + 1)))
            days = float(rng.choice(cfg["burst_days_choices"]))
            s, nb = seg("burst", cfg["burst_mult"], days=days)
            events.append({"bar": s, "kind": "up", "group": group, "days": days, "mult": cfg["burst_mult"]})
            events.append({"bar": s + nb, "kind": "down", "group": group, "days": days, "mult": cfg["burst_mult"]})

    seg("burnin", 1.0, days=cfg["burnin_days"])
    burst_block(cfg["n_bursts"] // 2, "burstsA")
    seg("long_calm", 1.0, days=cfg["long_calm_days"])
    s, n = seg("spike_stretch", 1.0, days=cfg["spike_stretch_days"])
    stride = int(cfg["stride"])
    for i in range(int(cfg["n_spikes"])):
        e = s + int((i + 0.5) * n / cfg["n_spikes"])
        e = e - (e % stride) + stride // 2          # a non-origin bar: K + 1 = 6 forecasts are pending
        events.append({"bar": e, "kind": "spike", "group": "spikes", "days": 0.0, "mult": float("nan")})
    seg("calm", 1.0, days=cfg["pre_plateau_calm_days"])
    s, n = seg("plateau", cfg["plateau_mult"], days=cfg["plateau_days"])
    events.append({"bar": s, "kind": "up", "group": "plateau", "days": cfg["plateau_days"], "mult": cfg["plateau_mult"]})
    events.append({"bar": s + n, "kind": "down", "group": "plateau", "days": cfg["plateau_days"], "mult": cfg["plateau_mult"]})
    seg("post_plateau_calm", 1.0, days=cfg["post_plateau_calm_days"])
    burst_block(cfg["n_bursts"] - cfg["n_bursts"] // 2, "burstsB")
    total = sum(s_["n_bars"] for s_ in segs)
    seg("tail_calm", 1.0, n_bars=max(int(cfg["min_bars"]) - total, 0) + int(cfg["horizon"]) + 1)

    T = sum(s_["n_bars"] for s_ in segs)
    sigma2 = np.full(T, float(cfg["sigma2_calm"]))
    for s_ in segs:
        sigma2[s_["start_bar"]: s_["start_bar"] + s_["n_bars"]] *= s_["mult"]
    events.sort(key=lambda d: d["bar"])
    for i, ev in enumerate(events):
        ev["event_id"] = i
    return sigma2, events, segs


def simulate_x(sigma2: np.ndarray, events: list[dict[str, Any]], cfg: dict[str, Any],
               rng: np.random.Generator) -> np.ndarray:
    x = sigma2 * rng.standard_t(int(cfg["t_dof"]), sigma2.shape[0]) ** 2
    spike_x = cfg["spike_x_over_base"] * cfg["horizon"] * cfg["sigma2_calm"] * cfg["base_mult"]
    for ev in events:
        if ev["kind"] == "spike":
            x[ev["bar"]] = spike_x
    return x


def calm_oracle_log_quantiles(cfg: dict[str, Any], rng: np.random.Generator) -> dict[float, float]:
    """Monte Carlo (1 - alpha) quantile of Y = sum of H iid sigma2_calm * t_5^2 (the calm oracle bound)."""
    n, H = int(cfg["oracle_mc_samples"]), int(cfg["horizon"])
    y = (cfg["sigma2_calm"] * rng.standard_t(int(cfg["t_dof"]), (n, H)) ** 2).sum(axis=1)
    return {float(a): float(np.log(np.quantile(y, 1.0 - a))) for a in cfg["alphas"]}


# ------------------------------------------------------------------------------------ labels
def label_origins(origins: np.ndarray, events: list[dict[str, Any]], segs: list[dict[str, Any]],
                  sigma2: np.ndarray, cfg: dict[str, Any]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Exclusive label per origin plus non-exclusive flags (post_up/post_down/post_spike windows)."""
    stride, H, L = int(cfg["stride"]), int(cfg["horizon"]), int(cfg["L"])
    bpd = int(cfg["bars_per_day"])
    ev_bars = np.array([e["bar"] for e in events])
    ev_kind = np.array([e["kind"] for e in events])
    n = origins.shape[0]
    labels = np.full(n, "calm", dtype=object)
    flags: dict[str, np.ndarray] = {}

    last = np.searchsorted(ev_bars, origins, side="right") - 1          # last event with bar <= t
    has_last = last >= 0
    since = np.where(has_last, (origins - ev_bars[np.maximum(last, 0)]) // stride, 10**9)
    recent = has_last & (since < L)
    for k in ("up", "down", "spike"):
        labels[recent & (ev_kind[np.maximum(last, 0)] == k)] = "post_" + k
    elevated = sigma2[origins] > cfg["sigma2_calm"] * 1.000001
    labels[(~recent) & elevated] = "elevated_steady"
    # a future up/spike event inside the target window (t, t+H] contaminates 'calm' outcomes
    nxt = np.searchsorted(ev_bars, origins, side="right")               # first event with bar > t
    has_next = nxt < len(ev_bars)
    next_bar = np.where(has_next, ev_bars[np.minimum(nxt, len(ev_bars) - 1)], 10**12)
    next_kind = ev_kind[np.minimum(nxt, len(ev_bars) - 1)]
    pre = has_next & (next_bar <= origins + H) & np.isin(next_kind, ["up", "spike"])
    labels[(~recent) & (~elevated) & pre] = "pre_event"
    labels[origins < cfg["burnin_days"] * bpd] = "burnin"

    for k in ("up", "down", "spike"):
        kb = ev_bars[ev_kind == k]
        j = np.searchsorted(kb, origins, side="right") - 1
        ok = j >= 0
        s = np.where(ok, (origins - kb[np.maximum(j, 0)]) // stride, 10**9)
        flags["post_" + k] = ok & (s < L)
    lc = next(s_ for s_ in segs if s_["kind"] == "long_calm")
    lo = lc["start_bar"] + cfg["long_calm_skip_days"] * bpd
    hi = lc["start_bar"] + lc["n_bars"] - H
    flags["long_calm"] = (origins >= lo) & (origins < hi)
    labels[flags["long_calm"]] = "long_calm"
    flags["calm"] = labels == "calm"
    flags["elevated_steady"] = labels == "elevated_steady"
    flags["pre_event"] = labels == "pre_event"
    flags["eval"] = labels != "burnin"
    return labels.astype(str), flags


# ----------------------------------------------------------------------------------- metrics
def method_grid(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    ms: list[dict[str, Any]] = [{"integrator": "delayed", "correction": "none", "window": 0}]
    for corr in ("resolved", "naive", "gated", "expected"):
        for W in cfg["windows"]:
            ms.append({"integrator": "delayed", "correction": corr, "window": int(W)})
    for W in cfg["windows"]:
        ms.append({"integrator": "when_known", "correction": "gated", "window": int(W)})
    ms.append({"integrator": "when_known", "correction": "none", "window": 0})
    return ms


def method_name(m: dict[str, Any]) -> str:
    return f"{m['integrator']}/{m['correction']}" + (f"(W={m['window']})" if m["window"] else "")


def known_miss_in_window(j: int, W: int, known_at: np.ndarray) -> int:
    """M at issue j: known misses among the last W issued forecasts (indices [j-W, j))."""
    if W <= 0 or j <= 0:
        return 0
    lo = max(0, j - W)
    return int(np.sum(known_at[lo:j] <= j))


def run_length_positive(c: np.ndarray, j0: int, cap: int) -> int:
    seg = c[j0: j0 + cap] > 0
    if seg.size == 0:
        return 0
    return int(seg.size if seg.all() else int(np.argmin(seg)))


def event_rows(run_id: str, arrays: dict[str, np.ndarray], origins: np.ndarray, events: list[dict[str, Any]],
               W: int, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    c, err, logu, theta = arrays["c"], arrays["err"], arrays["logu"], arrays["theta"]
    L = int(cfg["L"])
    n = c.shape[0]
    rows = []
    for ev in events:
        j0 = int(np.searchsorted(origins, ev["bar"], side="left"))     # first origin with t >= event bar
        if j0 < 1 or j0 + 2 * max(W, L) + 1 >= n:
            continue
        r: dict[str, Any] = {"run_id": run_id, "event_id": ev["event_id"], "kind": ev["kind"], "group": ev["group"],
                             "bar": ev["bar"], "j0": j0, "c_before": float(c[j0 - 1]), "c_first": float(c[j0]),
                             "dc_first": float(c[j0] - c[j0 - 1]),
                             "dc_max6": float(np.max(np.diff(c[j0 - 1: j0 + 6]))),
                             "rise3": float(c[j0 + 2] - c[j0 - 1]), "rise6": float(c[j0 + 5] - c[j0 - 1]),
                             "c_peak_L": float(np.max(c[j0: j0 + L])),
                             "origins_to_peak": int(np.argmax(c[j0: j0 + L])),
                             "M_before": known_miss_in_window(j0 - 1, W, arrays["known_at"]),
                             "M_first": known_miss_in_window(j0, W, arrays["known_at"]),
                             "runlen_pos": run_length_positive(c, j0, 4 * max(W, L)),
                             "frac_pos_W": float(np.mean(c[j0: j0 + W] > 0)) if W > 0 else 0.0,
                             "frac_pos_2W": float(np.mean(c[j0: j0 + 2 * W] > 0)) if W > 0 else 0.0,
                             "frac_neg_L": float(np.mean(c[j0: j0 + L] < 0)),
                             "exc_next_L": float(np.mean(err[j0: j0 + L])),
                             "mlogu_next_L": float(np.mean(logu[j0: j0 + L])),
                             "theta_before": float(theta[j0 - 1]), "theta_at_L": float(theta[j0 + L - 1])}
        r["dM_first"] = r["M_first"] - r["M_before"]
        rows.append(r)
    return rows


def summarize(run_id: str, m: dict[str, Any], alpha: float, eta: float, arrays: dict[str, np.ndarray],
              labels: np.ndarray, flags: dict[str, np.ndarray], ev_rows: list[dict[str, Any]],
              oracle_logq: float, cfg: dict[str, Any]) -> dict[str, Any]:
    c, err, logu, theta = arrays["c"], arrays["err"], arrays["logu"], arrays["theta"]
    ev = flags["eval"]
    K = math.ceil(cfg["horizon"] / cfg["stride"]) - 1
    W = int(m["window"])
    s: dict[str, Any] = {"run_id": run_id, "method": method_name(m), "integrator": m["integrator"],
                         "correction": m["correction"], "window": W, "alpha": alpha, "eta": eta, "K": K,
                         "tighten_feasible": (W > 0 and K / W < alpha - cfg["tau"]),
                         "n_eval": int(ev.sum()),
                         "p_cpos": float(np.mean(c[ev] > 0)), "p_cneg": float(np.mean(c[ev] < 0)),
                         "p_czero": float(np.mean(c[ev] == 0)),
                         "p_cmax": float(np.mean(c[ev] >= cfg["cmax"])), "p_cmin": float(np.mean(c[ev] <= -cfg["cmax"])),
                         "mean_c": float(np.mean(c[ev])),
                         "exc_all": float(np.mean(err[ev])), "mlogu_all": float(np.mean(logu[ev])),
                         "theta_all": float(np.mean(theta[ev]))}
    for lab in LABELS:
        f = flags[lab] & ev
        s[f"n_{lab}"] = int(f.sum())
        if f.sum() == 0:
            for k in ("exc", "mlogu", "theta", "c", "p_cpos", "p_cneg"):
                s[f"{k}_{lab}"] = float("nan")
            continue
        s[f"exc_{lab}"] = float(np.mean(err[f]))
        s[f"mlogu_{lab}"] = float(np.mean(logu[f]))
        s[f"theta_{lab}"] = float(np.mean(theta[f]))
        s[f"c_{lab}"] = float(np.mean(c[f]))
        s[f"p_cpos_{lab}"] = float(np.mean(c[f] > 0))
        s[f"p_cneg_{lab}"] = float(np.mean(c[f] < 0))
    s["oracle_gap_long_calm"] = s["mlogu_long_calm"] - oracle_logq
    # D5 false-widening: origins with c > 0 followed by <= alpha*L misses in the next L origins
    L = int(cfg["L"])
    cs = np.concatenate([[0], np.cumsum(err)])
    j = np.arange(c.shape[0])
    ok = ev & (c > 0) & (j + L < c.shape[0])
    if ok.any():
        nxt = cs[j[ok] + 1 + L] - cs[j[ok] + 1]
        s["false_widen_rate"] = float(np.mean(nxt <= alpha * L))
    else:
        s["false_widen_rate"] = float("nan")
    # M4 / M5 event aggregates
    df = pd.DataFrame(ev_rows)
    s["m4_pred_jump"] = cfg["kappa"] * ((K + 1) / W - alpha) if W > 0 else 0.0
    for kind, pre in (("burst_up", "bup"), ("spike", "spk"), ("burst_down", "bdn"), ("plateau_up", "pup"),
                      ("plateau_down", "pdn")):
        if df.empty:
            sub = df
        elif kind == "spike":
            sub = df[df.kind == "spike"]
        else:
            grp, k = kind.split("_")
            sub = df[(df.kind == k) & (df.group.str.startswith("bursts" if grp == "burst" else "plateau"))]
        s[f"n_{pre}"] = int(len(sub))
        for col in ("dc_first", "dc_max6", "rise3", "rise6", "c_peak_L", "dM_first", "runlen_pos",
                    "frac_pos_W", "frac_pos_2W", "frac_neg_L", "exc_next_L", "mlogu_next_L", "origins_to_peak"):
            s[f"{pre}_{col}_med"] = float(sub[col].median()) if len(sub) else float("nan")
            s[f"{pre}_{col}_mean"] = float(sub[col].mean()) if len(sub) else float("nan")
        s[f"{pre}_runlen_pos_max"] = int(sub["runlen_pos"].max()) if len(sub) else -1
        s[f"{pre}_runlen_pos_min"] = int(sub["runlen_pos"].min()) if len(sub) else -1
    return s


# ------------------------------------------------------------------------------------ driver
def git_sha() -> tuple[str, bool]:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
        return sha, dirty
    except Exception as e:  # pragma: no cover
        return f"unavailable: {e}", True


def print_tables(summary: pd.DataFrame, cfg: dict[str, Any]) -> None:
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    fmt = {c: "{:.3f}".format for c in summary.columns if summary[c].dtype.kind == "f"}
    K = math.ceil(cfg["horizon"] / cfg["stride"]) - 1
    print("\n=== D2 feasibility of the tightening branch (K/W < alpha - tau) ===")
    for W in cfg["windows"]:
        for a in cfg["alphas"]:
            print(f"  K={K} W={W} alpha={a}: K/W={K / W:.3f} {'<' if K / W < a - cfg['tau'] else '>='} alpha-tau={a - cfg['tau']:.3f}"
                  f" -> tightening {'feasible' if K / W < a - cfg['tau'] else 'INFEASIBLE'}")
    cols_sign = ["method", "p_cpos", "p_cneg", "p_czero", "p_cmax", "mean_c", "p_cneg_calm", "p_cneg_long_calm", "p_cpos_long_calm"]
    cols_cov = ["method", "exc_all", "exc_calm", "exc_long_calm", "exc_post_up", "exc_post_down", "exc_post_spike", "exc_elevated_steady"]
    cols_w = ["method", "mlogu_all", "mlogu_calm", "mlogu_long_calm", "mlogu_post_up", "mlogu_post_down", "oracle_gap_long_calm",
              "theta_all", "theta_calm", "theta_long_calm", "theta_post_down", "c_long_calm", "false_widen_rate"]
    cols_ev = ["method", "m4_pred_jump", "spk_dM_first_med", "spk_dc_first_med", "spk_runlen_pos_med", "bup_dM_first_med",
               "bup_dc_first_med", "bup_dc_max6_med", "bup_rise3_med", "bup_rise6_med", "bup_origins_to_peak_med",
               "bdn_runlen_pos_med", "bdn_runlen_pos_min", "bdn_runlen_pos_max", "bdn_frac_pos_W_med", "bdn_frac_neg_L_med",
               "pdn_runlen_pos_med"]
    for (a, e), g in summary.groupby(["alpha", "eta"], sort=False):
        hdr = f"alpha={a} eta={e}"
        for title, cols in (("D1 sign/magnitude of c", cols_sign), ("D4 exceedance by regime", cols_cov),
                            ("widths, theta, D5", cols_w), ("M4/M5 event statistics", cols_ev)):
            print(f"\n=== {title} [{hdr}] ===")
            print(g[cols].to_string(index=False, formatters=fmt))
    print("\n=== D7 width-coverage pairs (exceedance_all, mean log upper_all) per eta ===")
    piv = summary.pivot_table(index=["alpha", "method"], columns="eta", values=["exc_all", "mlogu_all", "exc_long_calm", "mlogu_long_calm"])
    print(piv.to_string(float_format="{:.4f}".format))
    print("\n=== M3 comparison: gated vs delayed/resolved at the same W ===")
    for (a, e), g in summary.groupby(["alpha", "eta"], sort=False):
        for W in cfg["windows"]:
            gd = g[(g.method == f"delayed/gated(W={W})")].iloc[0]
            rs = g[(g.method == f"delayed/resolved(W={W})")].iloc[0]
            print(f"  alpha={a} eta={e} W={W}: theta_calm gated-resolved={gd.theta_calm - rs.theta_calm:+.4f}"
                  f" theta_long_calm={gd.theta_long_calm - rs.theta_long_calm:+.4f}"
                  f" | exc_calm gated={gd.exc_calm:.4f} resolved={rs.exc_calm:.4f}"
                  f" | exc_long_calm gated={gd.exc_long_calm:.4f} resolved={rs.exc_long_calm:.4f}"
                  f" | mlogu_all gated={gd.mlogu_all:.4f} resolved={rs.mlogu_all:.4f} (exc_all {gd.exc_all:.4f} vs {rs.exc_all:.4f})"
                  f" | mlogu_long_calm {gd.mlogu_long_calm:.4f} vs {rs.mlogu_long_calm:.4f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "phase0_gate_pilot")
    ap.add_argument("--quick", action="store_true", help="smoke test: fewer bars/events (recorded in meta.json)")
    ap.add_argument("--no-forecasts", action="store_true", help="skip forecasts.parquet")
    args = ap.parse_args(argv)

    cfg = dict(CONFIG)
    if args.quick:
        cfg.update({"n_bursts": 4, "long_calm_days": 60, "long_calm_skip_days": 20, "spike_stretch_days": 40,
                    "n_spikes": 2, "plateau_days": 10, "post_plateau_calm_days": 30, "min_bars": 60_000,
                    "gap_days_range": [8, 12], "oracle_mc_samples": 50_000})
    t_start = time.perf_counter()
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = args.out / (f"{stamp}_seed{args.seed}" + ("_quick" if args.quick else ""))
    run_dir.mkdir(parents=True, exist_ok=False)
    sha, dirty = git_sha()
    meta: dict[str, Any] = {"run_id": run_dir.name, "seed": args.seed, "config": cfg, "git_sha": sha, "git_dirty": dirty,
                            "argv": sys.argv, "command": " ".join([sys.executable] + sys.argv), "cwd": str(Path.cwd()),
                            "python": sys.version, "numpy": np.__version__, "pandas": pd.__version__,
                            "platform": platform.platform(), "started_utc": stamp}
    print("CONFIG:", json.dumps({k: v for k, v in meta.items() if k != "config"}, indent=None))
    print("CONFIG.config:", json.dumps(cfg))

    rng_path = np.random.default_rng([args.seed, 1])
    rng_x = np.random.default_rng([args.seed, 2])
    rng_oracle = np.random.default_rng([args.seed, 3])
    sigma2, events, segs = build_regime_path(cfg, rng_path)
    x = simulate_x(sigma2, events, cfg, rng_x)
    oracle = calm_oracle_log_quantiles(cfg, rng_oracle)
    T = x.shape[0]
    H, stride = int(cfg["horizon"]), int(cfg["stride"])
    origins = np.arange(stride, T - H, stride)
    base = np.full(origins.shape[0], math.log(H * cfg["sigma2_calm"] * cfg["base_mult"]))
    labels, flags = label_origins(origins, events, segs, sigma2, cfg)
    meta.update({"n_bars": int(T), "n_origins": int(origins.shape[0]), "n_events": len(events),
                 "base_log_upper": float(base[0]), "calm_oracle_log_quantile": {str(k): v for k, v in oracle.items()},
                 "label_counts": {k: int(v) for k, v in zip(*np.unique(labels, return_counts=True))}})
    print(f"bars={T} origins={origins.shape[0]} events={len(events)} labels={meta['label_counts']}")
    print(f"base log upper={base[0]:.4f}; calm oracle log quantile={oracle}")
    pd.DataFrame(events).to_csv(run_dir / "regime_events.csv", index=False)
    pd.DataFrame(segs).to_csv(run_dir / "regime_segments.csv", index=False)

    summaries: list[dict[str, Any]] = []
    all_events: list[dict[str, Any]] = []
    fc_frames: list[pd.DataFrame] = []
    for alpha in cfg["alphas"]:
        for eta in cfg["etas"]:
            for m in method_grid(cfg):
                run_id = f"{method_name(m)}|a={alpha}|eta={eta}"
                t0 = time.perf_counter()
                cal = run_series(x, origins, base, alpha=float(alpha), horizon=H, eta=float(eta),
                                 integrator=m["integrator"], correction=m["correction"],
                                 window=int(m["window"]) if m["window"] else 48, kappa=float(cfg["kappa"]),
                                 tau=float(cfg["tau"]), cmax=float(cfg["cmax"]))
                assert cal.n_pending == 0, "unresolved tail forecasts"
                F = cal.forecasts
                assert len(F) == origins.shape[0] and all(f.resolved and not f.void for f in F)
                detect = np.array([-1 if f.detect_bar is None else f.detect_bar for f in F])
                arrays = {"c": np.array([f.correction for f in F]), "theta": np.array([f.theta for f in F]),
                          "logu": np.log(np.array([f.upper for f in F])), "err": np.array([f.err for f in F], dtype=int),
                          "miss_known": np.array([f.miss_known for f in F]), "detect_bar": detect,
                          "known_at": np.where(detect >= 0, np.searchsorted(origins, np.maximum(detect, 0), side="left"), 10**9)}
                ev_rows = event_rows(run_id, arrays, origins, events, int(m["window"]), cfg)
                all_events.extend(ev_rows)
                summ = summarize(run_id, m, float(alpha), float(eta), arrays, labels, flags, ev_rows, oracle[float(alpha)], cfg)
                summ["seconds"] = time.perf_counter() - t0
                summaries.append(summ)
                if not args.no_forecasts:
                    fc_frames.append(pd.DataFrame({"run_id": run_id, "idx": np.arange(len(F)), "issue_bar": origins,
                                                   "end_bar": origins + H, "base_log_upper": base, "theta": arrays["theta"],
                                                   "correction": arrays["c"], "log_upper": arrays["logu"], "err": arrays["err"],
                                                   "miss_known": arrays["miss_known"], "detect_bar": detect, "label": labels}))
                print(f"  done {run_id:40s} {summ['seconds']:.1f}s exc_all={summ['exc_all']:.4f} "
                      f"P(c<0)={summ['p_cneg']:.4f} P(c>0)={summ['p_cpos']:.4f}", flush=True)

    summary = pd.DataFrame(summaries)
    summary.to_csv(run_dir / "summary.csv", index=False)
    pd.DataFrame(all_events).to_csv(run_dir / "events.csv", index=False)
    if fc_frames:
        pd.concat(fc_frames, ignore_index=True).to_parquet(run_dir / "forecasts.parquet", index=False)
    buf = io.StringIO()
    with redirect_stdout(buf):
        print_tables(summary, cfg)
    print(buf.getvalue())
    (run_dir / "summary.txt").write_text(buf.getvalue())
    meta["elapsed_seconds"] = time.perf_counter() - t_start
    meta["outputs"] = sorted(p.name for p in run_dir.iterdir())
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"wrote {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
