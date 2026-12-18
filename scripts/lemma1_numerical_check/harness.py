"""Numerical falsification harness for Lemma 1 (docs/proofs/lemma1.md).

Runs EarlyFeedbackCalibrator on adversarial/random inputs and checks
  (i)  theta confinement at every credit event, every issue event, and the end;
  (ii) long-run coverage bound at every issue event.
B = max|s_i| over non-void forecasts (post hoc), C = cmax (task spec) and also C_act = max|c_i|.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "src"))  # repo src/
from evf.calibration import EarlyFeedbackCalibrator  # noqa: E402


# ----------------------------------------------------------------------------- DGPs
def gen_x(dgp: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Strictly positive squared returns (x > 0 so log Y is finite)."""
    base = 1e-6
    if dgp == "random":
        r = rng.standard_normal(n)
    elif dgp == "heavy":
        r = rng.standard_t(2.5, n)
    elif dgp == "shift_up":
        r = rng.standard_t(4, n)
        r[n // 2:] *= math.sqrt(50.0)
    elif dgp == "shift_down":
        r = rng.standard_t(4, n)
        r[n // 2:] /= math.sqrt(50.0)
    elif dgp == "alternating":
        # regime flips every 150 bars between x100 and /100 (adversarial for slow base)
        r = rng.standard_t(4, n)
        blk = (np.arange(n) // 150) % 2
        r = np.where(blk == 1, r * 10.0, r / 10.0)
    elif dgp == "spiky":
        # mostly tiny, with rare huge spikes (heavy right tail of x)
        r = rng.standard_normal(n) * 0.1
        spikes = rng.random(n) < 0.01
        r[spikes] = rng.standard_t(2.0, spikes.sum()) * 30.0
    else:
        raise ValueError(dgp)
    x = base * r ** 2
    x = np.maximum(x, 1e-300)  # keep strictly positive (avoid log 0)
    return x


def gen_base(base: str, x: np.ndarray, origins: np.ndarray, H: int, rng: np.random.Generator) -> np.ndarray:
    """Causal base log-upper bound b_i for each origin."""
    if base == "const":
        return np.full(len(origins), math.log(H * 1e-6 * 1.5))
    if base == "const_low":  # grossly too low -> misses until calibrator fixes it
        return np.full(len(origins), math.log(H * 1e-6 * 0.05))
    if base == "const_high":  # grossly too high -> covers until calibrator tightens
        return np.full(len(origins), math.log(H * 1e-6 * 50.0))
    if base == "rolling":
        # mean of last 48 bars (causal: bars <= origin), x2 safety; lagged response
        cs = np.concatenate([[0.0], np.cumsum(x)])
        out = np.empty(len(origins))
        for j, t in enumerate(origins):
            lo = max(0, t - 47)
            m = (cs[t + 1] - cs[lo]) / (t + 1 - lo)
            out[j] = math.log(max(H * m * 2.0, 1e-300))
        return out
    if base == "noisy":
        b = gen_base("rolling", x, origins, H, rng)
        return b + rng.standard_normal(len(origins)) * 0.5
    raise ValueError(base)


# ----------------------------------------------------------------------------- config
@dataclass
class Cfg:
    dgp: str
    base: str
    seed: int
    alpha: float
    horizon: int
    stride: int
    integrator: str
    correction: str
    tau: float
    cmax: float
    eta: float
    window: int
    theta0: float
    n_origins: int = 300
    kappa: float = 1.0


@dataclass
class Result:
    cfg: dict
    skipped: bool
    reason: str = ""
    K: int = 0
    max_pending: int = 0
    B: float = float("nan")
    C_act: float = float("nan")
    T: int = 0
    n_miss: int = 0
    # (i) with C = cmax
    viol_i: bool = False
    ratio_i: float = float("nan")  # max(theta_max/UB, theta_min/LB)
    overshoot_frac_i: float = float("nan")  # max excess beyond +-(B+C) as frac of allowance
    # (i) with C = C_act (stricter), only if (A3) holds with it
    viol_i_strict: Optional[bool] = None
    ratio_i_strict: float = float("nan")
    # (ii)
    viol_ii: bool = False
    ratio_ii: float = float("nan")
    ratio_ii_strict: float = float("nan")
    worst_ii_T: int = 0
    worst_ii_dev: float = float("nan")
    worst_ii_bound: float = float("nan")
    theta_min: float = float("nan")
    theta_max: float = float("nan")
    telescoping_ok: bool = True


def run_config(cfg: Cfg) -> Result:
    rng = np.random.default_rng(cfg.seed)
    H, s = cfg.horizon, cfg.stride
    n_bars = s * cfg.n_origins + H + 2  # extra bars so every forecast resolves
    x = gen_x(cfg.dgp, n_bars, rng)
    origins = np.arange(s, s * cfg.n_origins + 1, s)  # t_i = i*s, i = 1..n_origins
    b = gen_base(cfg.base, x, origins, H, rng)

    cal = EarlyFeedbackCalibrator(
        alpha=cfg.alpha, horizon=H, eta=cfg.eta, integrator=cfg.integrator,
        correction=cfg.correction, window=cfg.window, kappa=cfg.kappa, tau=cfg.tau,
        cmax=cfg.cmax, theta0=cfg.theta0,
    )
    # record theta at every credit event
    theta_trace = [cal.theta]
    orig_credit = cal._credit

    def rec_credit(f, amount):
        orig_credit(f, amount)
        theta_trace.append(cal.theta)

    cal._credit = rec_credit

    max_pending = 0
    oi = 0
    for k in range(n_bars):
        cal.observe_bar(k, float(x[k]))
        max_pending = max(max_pending, cal.n_pending)
        while oi < len(origins) and origins[oi] == k:
            cal.issue(k, float(b[oi]))
            oi += 1
            max_pending = max(max_pending, cal.n_pending)
    assert oi == len(origins)
    assert cal.n_pending == 0, "not all forecasts resolved"

    fc = cal.forecasts
    assert all(f.resolved and not f.void for f in fc)
    # post hoc scores: Y_i from the calibrator's own partial (exact same float sequence)
    Y = np.array([f.partial for f in fc])
    # cross-check against independent sum
    Y2 = np.array([x[f.issue_bar + 1: f.end_bar + 1].sum() for f in fc])
    assert np.allclose(Y, Y2, rtol=1e-9), "partial sum mismatch"
    bvec = np.array([f.base_log_upper for f in fc])
    sc = np.log(Y) - bvec
    B = float(np.max(np.abs(sc)))
    cvec = np.array([f.correction for f in fc])
    C_act = float(np.max(np.abs(cvec)))
    assert C_act <= cfg.cmax + 1e-12, "correction exceeds cmax"
    err = np.array([f.err for f in fc], dtype=float)
    thetas_issue = np.array([f.theta for f in fc])
    K = math.ceil(H / s) - 1
    alpha, eta = cfg.alpha, cfg.eta

    res = Result(cfg=asdict(cfg), skipped=False, K=K, max_pending=max_pending, B=B, C_act=C_act,
                 T=len(fc), n_miss=int(err.sum()))
    # (A5) check
    assert max_pending <= K + 1, f"pending {max_pending} > K+1={K+1}"
    # err consistency with score definition
    err_from_score = (sc > thetas_issue + cvec).astype(float)
    if not np.array_equal(err_from_score, err):
        # floating point boundary; report but do not treat as violation
        res.reason += f"err/score mismatch at {int((err_from_score != err).sum())} forecasts;"
    # telescoping
    tot_credit = sum(f.credited for f in fc)
    res.telescoping_ok = math.isclose(cal.theta - cfg.theta0, tot_credit, abs_tol=1e-9) and \
        math.isclose(tot_credit, eta * float(np.sum(err - alpha)), abs_tol=1e-9)

    all_theta = np.concatenate([theta_trace, thetas_issue, [cal.theta]])
    res.theta_min, res.theta_max = float(all_theta.min()), float(all_theta.max())

    def check_i(C):
        UB = (B + C) + (K + 1) * eta * (1 - alpha)
        LB = -(B + C) - (K + 1) * eta * alpha
        tol = 1e-9
        viol = (all_theta.max() > UB + tol) or (all_theta.min() < LB - tol)
        ratio = max(all_theta.max() / UB, all_theta.min() / LB)
        over = max((all_theta.max() - (B + C)) / ((K + 1) * eta * (1 - alpha)),
                   (-(B + C) - all_theta.min()) / ((K + 1) * eta * alpha))
        return viol, ratio, over

    def check_ii(C):
        T = np.arange(1, len(fc) + 1)
        means = np.cumsum(err) / T
        dev = np.abs(means - alpha)
        bound = 2 * (B + C) / (eta * T) + 2 * (K + 1) * max(alpha, 1 - alpha) / T
        r = dev / bound
        j = int(np.argmax(r))
        viol = bool(np.any(dev > bound + 1e-12))
        return viol, float(r[j]), int(T[j]), float(dev[j]), float(bound[j])

    # ---- primary: C = cmax
    C = cfg.cmax
    if abs(cfg.theta0) > B + C:
        res.skipped = True
        res.reason += f"(A3) fails: |theta0|={abs(cfg.theta0)} > B+C={B + C:.4f};"
        return res
    res.viol_i, res.ratio_i, res.overshoot_frac_i = check_i(C)
    res.viol_ii, res.ratio_ii, res.worst_ii_T, res.worst_ii_dev, res.worst_ii_bound = check_ii(C)
    # ---- strict: C = max|c_i| (valid under lemma as long as (A3) holds with it)
    if abs(cfg.theta0) <= B + C_act:
        v, r, _ = check_i(C_act)
        res.viol_i_strict, res.ratio_i_strict = v, r
        v2, r2, *_ = check_ii(C_act)
        res.viol_ii = res.viol_ii or v2
        res.ratio_ii_strict = r2
        res.viol_i_strict = v
    return res


if __name__ == "__main__":
    import time
    cfg = Cfg("shift_up", "const", 0, 0.1, 288, 12, "when_known", "gated", 0.0, 1.0, 1.0, 24, 0.0)
    t0 = time.time()
    r = run_config(cfg)
    print(f"{time.time() - t0:.2f}s", r)
