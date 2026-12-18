#!/usr/bin/env python
"""AcMCP / MACP / MPI fidelity test against the R package ``conformalForecast`` 0.2.0 (docs/phase_plan.md task 3.3).

Builds a toy AR(2) series with a rolling-origin point forecaster (fixed-coefficient AR(2) fitted by OLS on the
first ``initial`` observations, h = 1..H), lays the forecasts out exactly as ``cvforecast`` does (``MEAN`` /
``ERROR`` matrices, rows = target time), writes them to CSV, runs the R reference (``acmcp``, ``acp``,
``pid(scorecast = FALSE)``) and the Python port (:mod:`evf.acmcp`) on the identical matrices and compares every
emitted lower / upper bound elementwise (target: max abs difference <= ``--tol``, default 1e-8).

The R side hand-builds a ``c("cvforecast", "forecast")`` object from the matrices (the package has no entry point
for a raw error matrix); as a check of that construction it also runs the genuine ``cvforecast()`` on the same
series with the same forecaster and compares its ``MEAN`` / ``ERROR`` with the matrices built here, and compares
``acmcp()`` on the hand-built object with ``acmcp()`` on the genuine one.

R is located in this order (``--r-mode auto``): local ``Rscript`` with the package installed, else Nova over the
open ssh connection (``ssh -o BatchMode=yes nova``; never prompts for a password, so if the connection is closed it
fails instead of asking). Nothing is installed anywhere. Without R the script stops with exit code 3.

Outputs under ``--out/acmcp_fidelity_<UTC stamp>_seed<seed>[_quick]/`` (never overwritten): ``inputs/`` (CSV
matrices, configs, R script), ``r_out/`` (R results), ``comparison.csv`` (one row per config and quantity),
``summary.json``, ``summary.txt``, ``meta.json`` (config, seed, git SHA, versions of Python / R / packages, wall
time). Exit code 0 iff every comparison is within tolerance.

Usage:
    .venv/bin/python scripts/acmcp_fidelity.py --seed 0 --out results [--quick] [--r-mode auto|local|nova]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evf.acmcp as AC  # noqa: E402

LOCAL_RSCRIPT = "/usr/local/bin/Rscript"
NOVA_HOST = "nova"
NOVA_ROOT = "/work/classtmp/avalse/gaoevf/results/fidelity"
NOVA_MODULE = "r/4.5.1-py311-ggqalmr"
NOVA_RLIB = "/work/classtmp/avalse/gaoevf/envs/Rlib"
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]
DEFAULT_TOL = 1e-8

# --------------------------------------------------------------------------------------------------------------
# Configurations compared (id, method, parameters). `method` is the R function: acmcp | pid (scorecast = FALSE) | acp
# --------------------------------------------------------------------------------------------------------------
BASE = dict(alpha="0.1;0.05", ncal=10, rolling=False, integrate=True, scorecast=True, lr=0.1, gamma=0.005,
            KI=None, Tg=None, delta=0.01, Csat=None, ma_method="CSS-ML")


def _cfg(cid: str, method: str, **kw: Any) -> dict[str, Any]:
    d = dict(BASE)
    d.update(kw)
    d.update(id=cid, method=method)
    return d


FULL_CONFIGS = [
    _cfg("acmcp_default", "acmcp"),
    _cfg("acmcp_rolling30", "acmcp", rolling=True, ncal=30),
    _cfg("acmcp_css", "acmcp", ma_method="CSS"),
    _cfg("acmcp_noint", "acmcp", integrate=False),
    _cfg("acmcp_noscore", "acmcp", scorecast=False),
    _cfg("acmcp_params", "acmcp", lr=0.05, KI=2.5, Tg=500, delta=0.02, ncal=15, alpha="0.2;0.1"),
    _cfg("mpi_default", "pid", scorecast=False),
    _cfg("macp_default", "acp"),
    _cfg("macp_rolling", "acp", rolling=True, ncal=25, gamma=0.02),
    _cfg("macp_gamma", "acp", gamma=0.05, alpha="0.2"),
]
QUICK_CONFIGS = [FULL_CONFIGS[0], FULL_CONFIGS[6], FULL_CONFIGS[7]]


# --------------------------------------------------------------------------------------------------------------
# The embedded R driver (written next to the inputs so the exact code is part of the run record)
# --------------------------------------------------------------------------------------------------------------
R_SCRIPT = r'''# acmcp_fidelity.R -- written by scripts/acmcp_fidelity.py; reads <indir>, writes <outdir>.
args <- commandArgs(trailingOnly = TRUE)
indir <- args[1]; outdir <- args[2]
suppressPackageStartupMessages({library(forecast); library(conformalForecast)})
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
fmt <- function(x) ifelse(is.na(x), "NA", sprintf("%.17g", x))
# Inputs are binary little-endian doubles (R's text -> double conversion is not correctly rounded for 17-digit input,
# and the ARIMA fits inside acmcp are sensitive to 1-ulp input changes).
shp <- read.csv(file.path(indir, "shapes.csv"))
readbin <- function(f, nr, nc) {
  v <- readBin(file.path(indir, f), "double", n = nr * nc, size = 8, endian = "little")
  m <- matrix(v, nrow = nr, ncol = nc, byrow = TRUE); m[is.nan(m)] <- NA_real_; m
}
MEAN <- readbin("mean.bin", shp$mean_rows, shp$mean_cols); ERROR <- readbin("error.bin", shp$error_rows, shp$error_cols)
H <- ncol(ERROR)

mk_obj <- function(M, E) structure(list(MEAN = ts(M), ERROR = ts(E), level = c(90, 95), forward = TRUE, series = "toy"),
                                   class = c("cvforecast", "forecast"))
obj <- mk_obj(MEAN, ERROR)

write_bounds <- function(fit, path) {
  nl <- length(fit$LOWER); n <- nrow(fit$LOWER[[1]]); Hh <- ncol(fit$LOWER[[1]]); out <- vector("list", nl)
  for (i in seq_len(nl)) {
    lo <- as.matrix(fit$LOWER[[i]]); up <- as.matrix(fit$UPPER[[i]])
    out[[i]] <- data.frame(row = rep(seq_len(n), times = Hh), h = rep(seq_len(Hh), each = n), li = i,
                           lower = fmt(as.vector(lo)), upper = fmt(as.vector(up)))
  }
  write.csv(do.call(rbind, out), path, row.names = FALSE, quote = FALSE)
}
vec <- function(m) as.vector(as.matrix(m))
write_diag_pid <- function(fit, path) {
  m <- fit$model; nl <- length(fit$LOWER); n <- nrow(m$lr_update); Hh <- ncol(m$lr_update); out <- vector("list", nl)
  na <- rep(NA_real_, n * Hh)
  for (i in seq_len(nl)) {
    out[[i]] <- data.frame(row = rep(seq_len(n), times = Hh), h = rep(seq_len(Hh), each = n), li = i,
      lr = fmt(vec(m$lr_update)),
      integ_lo = fmt(if (!is.null(m$integrator)) vec(m$integrator$lower[[i]]) else na),
      integ_up = fmt(if (!is.null(m$integrator)) vec(m$integrator$upper[[i]]) else na),
      sc_lo = fmt(if (!is.null(m$scorecaster)) vec(m$scorecaster$lower) else na),
      sc_up = fmt(if (!is.null(m$scorecaster)) vec(m$scorecaster$upper) else na),
      qts_lo = fmt(unlist(lapply(seq_len(Hh), function(h) m$state[[h]]$qts_lower[, i]))),
      qts_up = fmt(unlist(lapply(seq_len(Hh), function(h) m$state[[h]]$qts_upper[, i]))))
  }
  write.csv(do.call(rbind, out), path, row.names = FALSE, quote = FALSE)
}
write_diag_acp <- function(fit, path) {
  m <- fit$model; nl <- length(fit$LOWER); n <- nrow(m$alpha_update$lower[[1]]); Hh <- ncol(m$alpha_update$lower[[1]])
  out <- vector("list", nl)
  for (i in seq_len(nl))
    out[[i]] <- data.frame(row = rep(seq_len(n), times = Hh), h = rep(seq_len(Hh), each = n), li = i,
      alpha_lo = fmt(vec(m$alpha_update$lower[[i]])), alpha_up = fmt(vec(m$alpha_update$upper[[i]])))
  write.csv(do.call(rbind, out), path, row.names = FALSE, quote = FALSE)
}

cfg <- read.csv(file.path(indir, "configs.csv"), stringsAsFactors = FALSE, na.strings = c("NA", ""))
timing <- data.frame(id = character(), seconds = numeric(), stringsAsFactors = FALSE)
echo <- data.frame(id = cfg$id,
  alpha = vapply(cfg$alpha, function(a) paste(sprintf("%.17g", as.numeric(strsplit(as.character(a), ";")[[1]])), collapse = ";"), ""),
  lr = fmt(cfg$lr), gamma = fmt(cfg$gamma), delta = fmt(cfg$delta), KI = fmt(cfg$KI), Tg = fmt(cfg$Tg), Csat = fmt(cfg$Csat))
write.csv(echo, file.path(outdir, "config_echo.csv"), row.names = FALSE, quote = FALSE)
for (k in seq_len(nrow(cfg))) {
  p <- cfg[k, ]
  alpha <- as.numeric(strsplit(as.character(p$alpha), ";")[[1]])
  a <- list(object = obj, alpha = alpha, ncal = p$ncal, rolling = as.logical(p$rolling))
  t0 <- proc.time()[["elapsed"]]
  if (p$method %in% c("acmcp", "pid")) {
    a <- c(a, list(integrate = as.logical(p$integrate), scorecast = as.logical(p$scorecast), lr = p$lr, delta = p$delta))
    if (p$method == "acmcp") a$ma_method <- p$ma_method
    if (p$method == "pid") a$symmetric <- FALSE
    if (!is.na(p$KI)) a$KI <- p$KI
    if (!is.na(p$Tg)) a$Tg <- p$Tg
    if (!is.na(p$Csat)) a$Csat <- p$Csat
    fit <- do.call(if (p$method == "acmcp") acmcp else pid, a)
    write_bounds(fit, file.path(outdir, paste0(p$id, ".csv")))
    write_diag_pid(fit, file.path(outdir, paste0(p$id, "_diag.csv")))
  } else {
    a <- c(a, list(gamma = p$gamma, symmetric = FALSE))
    fit <- do.call(acp, a)
    write_bounds(fit, file.path(outdir, paste0(p$id, ".csv")))
    write_diag_acp(fit, file.path(outdir, paste0(p$id, "_diag.csv")))
  }
  timing <- rbind(timing, data.frame(id = p$id, seconds = proc.time()[["elapsed"]] - t0))
  cat("done", p$id, "\n")
}
write.csv(timing, file.path(outdir, "timing.csv"), row.names = FALSE, quote = FALSE)

# --- layout check: the genuine cvforecast() on the same series / forecaster -----------------------------------
y <- readBin(file.path(indir, "y.bin"), "double", n = shp$n_y, size = 8, endian = "little")
par <- readBin(file.path(indir, "ar2.bin"), "double", n = 3, size = 8, endian = "little")
initial <- as.integer(scan(file.path(indir, "initial.csv"), quiet = TRUE))
ff <- function(x, h, level, phi1, phi2, mu, ...) {
  n <- length(x); a1 <- x[n] - mu; a2 <- x[n - 1] - mu; f <- numeric(h)
  for (i in seq_len(h)) { nx <- phi1 * a1 + phi2 * a2; f[i] <- mu + nx; a2 <- a1; a1 <- nx }
  lo <- matrix(f, h, length(level)); colnames(lo) <- paste0(level, "%")
  structure(list(mean = ts(f), lower = lo, upper = lo), class = "forecast")
}
cv <- cvforecast(y, ff, h = H, level = c(90, 95), forward = TRUE, initial = initial,
                 phi1 = par[1], phi2 = par[2], mu = par[3])
write.table(fmt(as.matrix(cv$MEAN)), file.path(outdir, "cv_mean.csv"), row.names = FALSE, col.names = FALSE, quote = FALSE, sep = ",")
write.table(fmt(as.matrix(cv$ERROR)), file.path(outdir, "cv_error.csv"), row.names = FALSE, col.names = FALSE, quote = FALSE, sep = ",")
fit_cv <- acmcp(cv, alpha = c(0.1, 0.05))
fit_hb <- acmcp(obj, alpha = c(0.1, 0.05))
write_bounds(fit_cv, file.path(outdir, "cv_acmcp_default.csv"))
d <- max(abs(vec(fit_cv$UPPER[[1]]) - vec(fit_hb$UPPER[[1]])), abs(vec(fit_cv$LOWER[[2]]) - vec(fit_hb$LOWER[[2]])), na.rm = TRUE)
writeLines(sprintf("%.17g", d), file.path(outdir, "cv_vs_handbuilt_maxdiff.txt"))
writeLines(c(R.version.string, R.version$platform,
             paste("forecast", as.character(packageVersion("forecast"))),
             paste("conformalForecast", as.character(packageVersion("conformalForecast"))),
             paste("ggdist", as.character(packageVersion("ggdist")))), file.path(outdir, "versions.txt"))
cat("ALL_DONE\n")
'''


# --------------------------------------------------------------------------------------------------------------
# Toy data
# --------------------------------------------------------------------------------------------------------------
def make_toy(seed: int, n: int, initial: int, H: int) -> dict[str, Any]:
    """AR(2) with a variance and level shift (so trackers and integrators actually move) and a mild MA(1) part
    that the fixed AR(2) forecaster does not model (so multi-step errors are serially dependent)."""
    rng = np.random.default_rng(seed)
    phi = (0.55, -0.25)
    mu0, theta = 0.5, 0.3
    shift_at = int(0.55 * n)
    eps = rng.standard_normal(n + 1)
    eps[shift_at + 1:] *= 1.8
    y = np.zeros(n)
    prev = [mu0, mu0]
    for t in range(n):
        mu_t = mu0 + (1.0 if t >= shift_at else 0.0)
        z1, z2 = prev[0] - mu0, prev[1] - mu0
        val = mu_t + phi[0] * z1 + phi[1] * z2 + eps[t + 1] + theta * eps[t]
        y[t] = val
        prev = [val, prev[0]]
    # fixed AR(2): OLS on the first `initial` observations only (no look-ahead in the toy forecaster)
    yy = y[:initial]
    X = np.column_stack((np.ones(initial - 2), yy[1:-1], yy[:-2]))
    b = np.linalg.lstsq(X, yy[2:], rcond=None)[0]
    phi1, phi2 = float(b[1]), float(b[2])
    mu = float(b[0] / (1 - phi1 - phi2))
    F = np.full((n, H), np.nan)
    for o in range(initial - 1, n):
        a1, a2 = y[o] - mu, (y[o - 1] - mu)
        for h in range(H):
            nx = phi1 * a1 + phi2 * a2
            F[o, h] = mu + nx
            a2, a1 = a1, nx
    mean, err = AC.cv_matrices(y, F, initial=initial, forward=True)
    return {"y": y, "F": F, "mean": mean, "error": err, "ar2": (phi1, phi2, mu), "initial": initial, "H": H}


def _write_matrix(path: Path, m: np.ndarray) -> None:
    pd.DataFrame(m).to_csv(path, header=False, index=False, na_rep="NA", float_format="%.17g")


# --------------------------------------------------------------------------------------------------------------
# R access
# --------------------------------------------------------------------------------------------------------------
def _run(cmd: Sequence[str], timeout: float, input_: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout, input=input_)


def local_r_ok() -> bool:
    rs = LOCAL_RSCRIPT if Path(LOCAL_RSCRIPT).exists() else shutil.which("Rscript")
    if not rs:
        return False
    try:
        r = _run([rs, "-e", 'quit(status = !(requireNamespace("conformalForecast", quietly = TRUE) && '
                            'requireNamespace("forecast", quietly = TRUE)))'], 120)
    except Exception:
        return False
    return r.returncode == 0


def _nova_shell(body: str) -> str:
    return (f"module purge >/dev/null 2>&1; module load {NOVA_MODULE} >/dev/null 2>&1; "
            f"export R_LIBS_USER={NOVA_RLIB}; {body}")


def nova_r_ok() -> bool:
    try:
        if _run(["ssh", *SSH_OPTS, NOVA_HOST, "true"], 30).returncode != 0:
            return False
        r = _run(["ssh", *SSH_OPTS, NOVA_HOST,
                  _nova_shell('Rscript -e \'quit(status = !requireNamespace("conformalForecast", quietly = TRUE))\'')], 180)
    except Exception:
        return False
    return r.returncode == 0


def detect_r_mode(prefer: str = "auto") -> str | None:
    """'local', 'nova' or None. ``prefer`` in {'auto', 'local', 'nova'}; env EVF_ACMCP_R=skip disables everything."""
    if os.environ.get("EVF_ACMCP_R", "") == "skip":
        return None
    if prefer in ("auto", "local") and local_r_ok():
        return "local"
    if prefer in ("auto", "nova") and nova_r_ok():
        return "nova"
    return None


def run_reference(mode: str, run_dir: Path, run_id: str, log: list[str]) -> Path:
    """Run R_SCRIPT on run_dir/inputs and return the directory holding the R outputs (run_dir/r_out)."""
    indir, outdir = run_dir / "inputs", run_dir / "r_out"
    outdir.mkdir(exist_ok=False)
    if mode == "local":
        rs = LOCAL_RSCRIPT if Path(LOCAL_RSCRIPT).exists() else shutil.which("Rscript")
        r = _run([rs, str(indir / "acmcp_fidelity.R"), str(indir), str(outdir)], 3600)
        (run_dir / "r_stdout.txt").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
        if r.returncode != 0 or "ALL_DONE" not in r.stdout:
            raise RuntimeError(f"local R run failed (see {run_dir / 'r_stdout.txt'})")
        return outdir
    remote = f"{NOVA_ROOT}/{run_id}"
    log.append(f"nova dir {remote}")
    r = _run(["ssh", *SSH_OPTS, NOVA_HOST, f"mkdir -p {remote}/in"], 60)
    if r.returncode != 0:
        raise RuntimeError(f"ssh mkdir failed: {r.stderr}")
    files = [str(p) for p in sorted(indir.iterdir())]
    r = _run(["scp", *SSH_OPTS, "-q", *files, f"{NOVA_HOST}:{remote}/in/"], 300)
    if r.returncode != 0:
        raise RuntimeError(f"scp to nova failed: {r.stderr}")
    r = _run(["ssh", *SSH_OPTS, NOVA_HOST,
              _nova_shell(f"cd {remote} && Rscript in/acmcp_fidelity.R in out")], 3600)
    (run_dir / "r_stdout.txt").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr)
    if r.returncode != 0 or "ALL_DONE" not in r.stdout:
        raise RuntimeError(f"nova R run failed (see {run_dir / 'r_stdout.txt'})")
    r = _run(["scp", *SSH_OPTS, "-q", "-r", f"{NOVA_HOST}:{remote}/out/.", str(outdir)], 300)
    if r.returncode != 0:
        raise RuntimeError(f"scp from nova failed: {r.stderr}")
    return outdir


# --------------------------------------------------------------------------------------------------------------
# Python side and comparison
# --------------------------------------------------------------------------------------------------------------
def _alphas(cfg: dict[str, Any]) -> list[float]:
    return [float(a) for a in str(cfg["alpha"]).split(";")]


def run_port(cfg: dict[str, Any], mean: np.ndarray, error: np.ndarray) -> dict[str, Any]:
    alpha = _alphas(cfg)
    if cfg["method"] == "acp":
        return AC.run_macp(error, mean, alpha, gamma=cfg["gamma"], ncal=cfg["ncal"], rolling=cfg["rolling"])
    kw = dict(ncal=cfg["ncal"], rolling=cfg["rolling"], integrate=cfg["integrate"], lr=cfg["lr"], delta=cfg["delta"],
              Tg=cfg["Tg"], Csat=cfg["Csat"], KI=cfg["KI"])
    if cfg["method"] == "pid":
        return AC.run_mpi(error, mean, alpha, **kw)
    return AC.run_acmcp(error, mean, alpha, scorecast=cfg["scorecast"], ma_method=cfg["ma_method"], **kw)


def _long_to_array(df: pd.DataFrame, cols: Sequence[str], nl: int, n: int, H: int) -> dict[str, np.ndarray]:
    out = {c: np.full((nl, n, H), np.nan) for c in cols}
    li, rw, hh = df["li"].to_numpy(int) - 1, df["row"].to_numpy(int) - 1, df["h"].to_numpy(int) - 1
    for c in cols:
        out[c][li, rw, hh] = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
    return out


def abs_diff(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, dict[str, int]]:
    """Elementwise |a-b| with NaN/Inf conventions: equal NaN or equal-signed Inf -> 0, one-sided NaN/Inf -> inf."""
    d = np.zeros(a.shape)
    na, nb = np.isnan(a), np.isnan(b)
    mism_nan = na != nb
    both_ok = ~na & ~nb
    ia, ib = np.isinf(a), np.isinf(b)
    mism_inf = both_ok & ((ia != ib) | (ia & ib & (np.sign(a) != np.sign(b))))
    fin = both_ok & ~ia & ~ib
    d[fin] = np.abs(a[fin] - b[fin])
    d[mism_nan | mism_inf] = np.inf
    return d, {"nan_mismatch": int(mism_nan.sum()), "inf_mismatch": int(mism_inf.sum()),
               "n_compared": int(both_ok.sum()), "n_nan_both": int((na & nb).sum())}


def first_divergence(cfg: dict[str, Any], dl: np.ndarray, du: np.ndarray, tol: float, py_diag: dict[str, np.ndarray],
                     r_diag: dict[str, np.ndarray] | None) -> dict[str, Any] | None:
    """Earliest iteration (origin row t, horizon h) at which an emitted bound differs by more than ``tol`` (rows 1-based
    as in R), with the first term of the recursion that differs there."""
    bad = np.argwhere((dl > tol) | (du > tol))  # (level, row0, h0)
    if bad.size == 0:
        return None
    # the bound in row r = t + h (1-based) is computed at iteration t = r - h
    keys = [(int(r0 + 1 - (h0 + 1)), int(h0 + 1), int(li)) for li, r0, h0 in bad]
    t, h, li = min(keys)
    row0 = t + h - 1
    info: dict[str, Any] = {"iteration_t": t, "h": h, "level_index": li, "target_row": t + h,
                            "lower_diff": float(dl[li, row0, h - 1]), "upper_diff": float(du[li, row0, h - 1])}
    if r_diag is not None:
        terms: dict[str, float] = {}
        for name, src in (("lr", ("lr_update", None)), ("integ_up", ("integrator_upper", li)), ("integ_lo", ("integrator_lower", li)),
                          ("sc_up", ("scorecaster_upper", None)), ("sc_lo", ("scorecaster_lower", None)),
                          ("qts_up", ("qts_upper", li)), ("qts_lo", ("qts_lower", li))):
            key, lvl = src
            if name not in r_diag or key not in py_diag:
                continue
            a, b = py_diag[key], r_diag[name]
            if name == "lr":  # indexed by origin row t (not t + h)
                pv, rv = a[t - 1, h - 1], b[0, t - 1, h - 1]
            elif lvl is None:
                pv, rv = a[row0, h - 1], b[0, row0, h - 1]
            else:
                pv, rv = a[lvl, row0, h - 1], b[lvl, row0, h - 1]
            if np.isnan(pv) and np.isnan(rv):
                terms[name] = 0.0
            elif np.isfinite(pv) and np.isfinite(rv):
                terms[name] = float(abs(pv - rv))
            else:
                terms[name] = 0.0 if pv == rv else float("inf")
        info["terms_abs_diff_at_iteration"] = terms
    return info


def compare_config(cfg: dict[str, Any], routdir: Path, mean: np.ndarray, error: np.ndarray, tol: float
                   ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    nl, n, H = len(_alphas(cfg)), mean.shape[0], mean.shape[1]
    ref = pd.read_csv(routdir / f"{cfg['id']}.csv", na_values=["NA"])
    r_b = _long_to_array(ref, ["lower", "upper"], nl, n, H)
    dg = pd.read_csv(routdir / f"{cfg['id']}_diag.csv", na_values=["NA"])
    dcols = [c for c in dg.columns if c not in ("row", "h", "li")]
    r_d = _long_to_array(dg, dcols, nl, n, H)
    t0 = time.perf_counter()
    py = run_port(cfg, mean, error)
    port_seconds = time.perf_counter() - t0
    # R sorts alpha decreasingly; the port does too, so level index i is the same on both sides
    dl, sl = abs_diff(py["lower"], r_b["lower"])
    du, su = abs_diff(py["upper"], r_b["upper"])
    rows = []
    for name, d, s in (("lower", dl, sl), ("upper", du, su)):
        fin = d[np.isfinite(d)]
        rows.append({"config": cfg["id"], "method": cfg["method"], "quantity": name,
                     "max_abs_diff": float(d.max()) if d.size else 0.0,
                     "max_abs_diff_finite": float(fin.max()) if fin.size else 0.0,
                     "n_compared": s["n_compared"], "n_nan_both": s["n_nan_both"],
                     "nan_mismatch": s["nan_mismatch"], "inf_mismatch": s["inf_mismatch"],
                     "n_bounds_emitted": int(np.isfinite(py[name]).sum()), "port_seconds": port_seconds})
    # diagnostic matrices
    pd_diag = py["diagnostics"]
    diag_rows = []
    if cfg["method"] in ("acmcp", "pid"):
        pairs = {"lr": ("lr_update", None), "integ_lo": ("integrator_lower", "lvl"), "integ_up": ("integrator_upper", "lvl"),
                 "sc_lo": ("scorecaster_lower", None), "sc_up": ("scorecaster_upper", None),
                 "qts_lo": ("qts_lower", "lvl"), "qts_up": ("qts_upper", "lvl")}
    else:
        pairs = {"alpha_lo": ("alpha_lower", "lvl"), "alpha_up": ("alpha_upper", "lvl")}
    for rname, (pname, kind) in pairs.items():
        if rname not in r_d:
            continue
        pv = pd_diag[pname]
        if kind is None:  # (n, H) -> (1, n, H)
            pv = pv[None]
        rv = r_d[rname] if kind else r_d[rname][:1]
        d, s = abs_diff(pv, rv)
        fin = d[np.isfinite(d)]
        diag_rows.append({"config": cfg["id"], "method": cfg["method"], "quantity": f"diag:{rname}",
                          "max_abs_diff": float(d.max()), "max_abs_diff_finite": float(fin.max()) if fin.size else 0.0,
                          "n_compared": s["n_compared"], "n_nan_both": s["n_nan_both"], "nan_mismatch": s["nan_mismatch"],
                          "inf_mismatch": s["inf_mismatch"], "n_bounds_emitted": 0, "port_seconds": port_seconds})
    div = first_divergence(cfg, dl, du, tol, pd_diag, r_d if cfg["method"] in ("acmcp", "pid") else None)
    extra = {"first_divergence": div, "n_scorecast_failures_port": py.get("n_scorecast_failures"),
             "max_abs_diff_bounds": max(rows[0]["max_abs_diff"], rows[1]["max_abs_diff"])}
    return rows + diag_rows, extra


def param_echo_check(routdir: Path, configs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The numeric parameters R parsed from configs.csv must equal the Python floats bit for bit."""
    echo = pd.read_csv(routdir / "config_echo.csv", dtype=str, keep_default_na=False).set_index("id")
    bad: list[str] = []
    for c in configs:
        row = echo.loc[c["id"]]
        if [float(a) for a in row["alpha"].split(";")] != _alphas(c):
            bad.append(f"{c['id']}:alpha")
        for k in ("lr", "gamma", "delta", "KI", "Tg", "Csat"):
            want = c[k]
            got = row[k]
            if want is None:
                ok = got == "NA"
            else:
                ok = got != "NA" and float(got) == float(want)
            if not ok:
                bad.append(f"{c['id']}:{k}")
    return {"ok": not bad, "mismatches": bad}


def layout_check(routdir: Path, mean: np.ndarray, error: np.ndarray) -> dict[str, Any]:
    cvm = pd.read_csv(routdir / "cv_mean.csv", header=None, na_values=["NA"]).to_numpy(float)
    cve = pd.read_csv(routdir / "cv_error.csv", header=None, na_values=["NA"]).to_numpy(float)
    out: dict[str, Any] = {"shape_mean_equal": cvm.shape == mean.shape, "shape_error_equal": cve.shape == error.shape}
    if out["shape_mean_equal"] and out["shape_error_equal"]:
        dm, sm = abs_diff(mean, cvm)
        de, se = abs_diff(error, cve)
        out.update(max_abs_diff_mean=float(dm.max()), max_abs_diff_error=float(de.max()),
                   nan_mismatch_mean=sm["nan_mismatch"], nan_mismatch_error=se["nan_mismatch"])
    out["acmcp_cvforecast_vs_handbuilt_max_abs_diff"] = float((routdir / "cv_vs_handbuilt_maxdiff.txt").read_text().strip())
    return out


# --------------------------------------------------------------------------------------------------------------
# Bookkeeping
# --------------------------------------------------------------------------------------------------------------
def git_info() -> tuple[str, bool]:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
        return sha, dirty
    except Exception as e:  # pragma: no cover
        return f"unavailable: {e}", True


def make_run_dir(out: Path, seed: int, quick: bool) -> Path:
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(out) / f"acmcp_fidelity_{stamp}_seed{seed}{'_quick' if quick else ''}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    ap.add_argument("--quick", action="store_true", help="short series, 3 configs, H = 2")
    ap.add_argument("--r-mode", choices=["auto", "local", "nova"], default="auto")
    ap.add_argument("--n", type=int, default=None, help="series length (default 260; quick 90)")
    ap.add_argument("--initial", type=int, default=None, help="first forecast origin, 1-based (default 100; quick 40)")
    ap.add_argument("--horizon", type=int, default=None, help="H (default 3; quick 2)")
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL)
    args = ap.parse_args(argv)
    t_start = time.perf_counter()
    n = args.n or (90 if args.quick else 260)
    initial = args.initial or (40 if args.quick else 100)
    H = args.horizon or (2 if args.quick else 3)
    configs = QUICK_CONFIGS if args.quick else FULL_CONFIGS
    # quick mode runs H = 2; configs are valid for any H >= 1

    mode = detect_r_mode(args.r_mode)
    if mode is None:
        print("No R reference available (neither local Rscript with conformalForecast nor the Nova ssh path); "
              "nothing was run.", file=sys.stderr)
        return 3
    run_dir = make_run_dir(args.out, args.seed, args.quick)
    indir = run_dir / "inputs"
    indir.mkdir()
    toy = make_toy(args.seed, n, initial, H)
    _write_matrix(indir / "mean_readable.csv", toy["mean"])
    _write_matrix(indir / "error_readable.csv", toy["error"])
    for name, arr in (("mean", toy["mean"]), ("error", toy["error"]), ("y", toy["y"]), ("ar2", np.asarray(toy["ar2"]))):
        np.ascontiguousarray(arr, dtype="<f8").tofile(indir / f"{name}.bin")  # C order, exact doubles
    pd.DataFrame([{"mean_rows": toy["mean"].shape[0], "mean_cols": toy["mean"].shape[1], "error_rows": toy["error"].shape[0],
                   "error_cols": toy["error"].shape[1], "n_y": toy["y"].size}]).to_csv(indir / "shapes.csv", index=False)
    (indir / "initial.csv").write_text(f"{initial}\n")
    cfg_df = pd.DataFrame(configs)
    cfg_df.to_csv(indir / "configs.csv", index=False, na_rep="NA")
    (indir / "acmcp_fidelity.R").write_text(R_SCRIPT)
    log: list[str] = []
    print(f"run dir {run_dir}  (R mode: {mode}; n={n}, initial={initial}, H={H}, "
          f"ERROR {toy['error'].shape}, MEAN {toy['mean'].shape})")
    routdir = run_reference(mode, run_dir, run_dir.name, log)

    all_rows: list[dict[str, Any]] = []
    extras: dict[str, Any] = {}
    for cfg in configs:
        rows, extra = compare_config(cfg, routdir, toy["mean"], toy["error"], args.tol)
        all_rows += rows
        extras[cfg["id"]] = extra
        print(f"  {cfg['id']:<18s} max |py - R| over bounds = {extra['max_abs_diff_bounds']:.3e}"
              + (f"   first divergence {extra['first_divergence']}" if extra["first_divergence"] else ""))
    comp = pd.DataFrame(all_rows)
    comp.to_csv(run_dir / "comparison.csv", index=False)
    layout = layout_check(routdir, toy["mean"], toy["error"])
    echo_chk = param_echo_check(routdir, configs)
    bounds_ok = bool((comp[comp["quantity"].isin(["lower", "upper"])]["max_abs_diff"] <= args.tol).all())
    layout_ok = bool(layout.get("max_abs_diff_mean", 1.0) <= 1e-12 and layout.get("max_abs_diff_error", 1.0) <= 1e-12
                     and layout["acmcp_cvforecast_vs_handbuilt_max_abs_diff"] <= 1e-12)
    summary = {"pass": bounds_ok, "tolerance": args.tol, "r_mode": mode, "layout_check": layout, "layout_ok": layout_ok,
               "param_echo_check": echo_chk,
               "max_abs_diff_bounds_overall": float(comp[comp["quantity"].isin(["lower", "upper"])]["max_abs_diff"].max()),
               "per_config": extras}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    r_versions = (routdir / "versions.txt").read_text().splitlines() if (routdir / "versions.txt").exists() else []
    sha, dirty = git_info()
    import scipy
    meta = {"run_id": run_dir.name, "seed": args.seed, "config": {"n": n, "initial": initial, "H": H, "tol": args.tol,
            "configs": configs, "r_mode": mode, "nova_dir": f"{NOVA_ROOT}/{run_dir.name}" if mode == "nova" else None},
            "git_sha": sha, "git_dirty": dirty, "argv": list(sys.argv), "python": sys.version, "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__, "platform": platform.platform(), "device": "cpu",
            "r_versions": r_versions, "wall_seconds": time.perf_counter() - t_start}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    lines = [f"run {run_dir.name}: {'PASS' if bounds_ok else 'FAIL'} (tol {args.tol:g}); layout check {'ok' if layout_ok else 'NOT ok'}: {layout}; "
             f"parameter echo {'ok' if echo_chk['ok'] else 'MISMATCH ' + str(echo_chk['mismatches'])}",
             comp.to_string(index=False)]
    (run_dir / "summary.txt").write_text("\n".join(lines) + "\n")
    print(lines[0])
    return 0 if bounds_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
