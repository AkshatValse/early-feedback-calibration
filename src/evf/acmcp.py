"""Python port of the multi-step conformal baselines of the R package ``conformalForecast`` 0.2.0.

Ported (behaviour of the *package*, not of the paper; see docs/literature.md section 7 and
docs/acmcp_fidelity.md for the verified differences):

* :class:`AcMCP` -- ``acmcp()``: two independent one-sided PID-style quantile trackers per horizon (on ``e`` and
  ``-e``) plus a saturated integrator and, for ``h > 1``, the MA/linear-regression scorecaster.
* :class:`MACP`  -- ``acp()`` (asymmetric, ``symmetric = FALSE``): multi-step adaptive conformal prediction
  (ACI-style alpha tracking per horizon on the empirical error quantiles).
* :class:`MPI`   -- ``pid(scorecast = FALSE)``: the trackers plus the saturated integrator, no scorecaster.
  (This is :class:`AcMCP` with ``scorecast=False``; the R body of ``pid()`` and ``acmcp()`` is identical there.)

The scorecaster for ``h > 1`` needs ``forecast::Arima(order = c(0, 0, h - 1), method = "CSS-ML")``. Python has no
CSS-ML implementation (statsmodels offers state-space MLE only), so :func:`fit_ma_mean` ports the relevant branch of
R's ``stats::arima`` (CSS optimisation, then exact-likelihood optimisation, both with R's ``optim(method = "BFGS")``
reproduced in :func:`optim_bfgs`). Only the intercept of the fitted MA(q)+mean model is needed: the h-step forecast
of an MA(h-1) model is its mean.

Conventions (identical to the R objects, 0-based here):

* ``errors[t, h-1]``  = ``e_{t|t-h}`` = actual at target row ``t`` minus the h-step forecast issued at row ``t-h``
  (R: ``object$ERROR``; NaN where the forecast origin precedes the first one). Row ``t`` is the *target* time.
* ``means[t, h-1]``   = the h-step point forecast *for* target row ``t`` (R: ``object$MEAN``; has ``H`` more rows
  than ``errors`` when ``forward=True``, ``H - 1`` more when ``forward=False``). In our one-sided usage the "point
  forecast" is the base model's log upper bound and the "error" is ``log Y - b``.
* ``update(t)`` consumes ``errors[t, :]`` (and nothing after it) and fixes the bounds *issued at origin t* for the
  targets ``t + 1 .. t + H``: ``lower/upper[level, t + h, h - 1]``. Bounds are emitted from R row
  ``t >= ncal + h - 1`` (0-based ``t >= ncal + h - 2``); earlier entries are NaN.

Deliberately reproduced package behaviours (each is a place a "clean" implementation would differ):

1. The integrator argument is ``sum_{i=h..t} (1{miss_i} - alpha/2)`` over *all* rows since the start of the
   horizon column and it is passed through ``KI * tan(x * log m / (Csat * m))`` with ``m = t - h + 1``; the tan is
   clamped to +-Inf outside (-pi/2, pi/2) and the integrator is 0 at ``m = 1``.
2. Trackers start at row ``h`` with state 0 and run silently (no bounds emitted) until ``t >= ncal + h - 1``; the
   scorecaster is also off during that burn-in.
3. The learning rate is ``lr * (max - min)`` of the error window (``lr`` while the window has one element),
   not the paper's ``0.01 * Bhat``.
4. For ``h > 1`` the linear-regression half of the scorecaster is fed ``scorecaster_upper[t - h + 1 + j, j]``
   (R rows), i.e. the shorter-horizon scorecasts issued at origin ``t - h + 1`` rather than at ``t`` (the paper's
   Eq. 8 has origin ``t``). ``regressor_origin="current"`` is a *non-reference* variant that uses origin ``t``;
   it is NOT covered by the fidelity test.
5. A failed scorecast (non-finite regressors, a failing ARIMA fit, singular Hessian ...) contributes 0.
6. ``KI`` defaults to ``max |ERROR|`` over the *whole* matrix and ``Tg`` to ``nrow(ERROR)``: that default looks
   ahead of the current row. Pass ``KI`` (and ``Tg``) explicitly in any online use.
7. A non-finite error at a processed row makes the package crash in the saturation (``if (NA)``); this port raises
   ``ValueError`` for AcMCP/MPI and carries ``alpha_t`` forward (as the package does) in MACP.

Everything here is deterministic: no random numbers are drawn anywhere.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg as sla
from scipy.signal import lfilter

__all__ = [
    "AcMCP", "MACP", "MPI", "ArimaFitError", "OptimResult", "MAFit",
    "run_acmcp", "run_macp", "run_mpi", "one_sided_upper",
    "mytan", "saturation_fn_log", "default_csat", "learning_rate", "tracker_step",
    "optim_bfgs", "optim_hessian", "fit_ma_mean", "ma_invert", "weighted_quantile_type1", "cv_matrices",
]

EPS = float(np.finfo(float).eps)
#: R's ``optim`` default ``reltol``: sqrt(.Machine$double.eps).
R_REL_TOL = math.sqrt(EPS)


# --------------------------------------------------------------------------------------------------------------
# R's optim(method = "BFGS"): the C routine vmmin plus the numerical gradient and Hessian of optim.c
# --------------------------------------------------------------------------------------------------------------
class ArimaFitError(RuntimeError):
    """The R fit would have raised an error (the package turns that into a failed scorecast, i.e. 0)."""


@dataclass(frozen=True)
class OptimResult:
    """Mirror of the fields of R's ``optim`` result that we use (``par`` is unscaled)."""
    par: np.ndarray
    value: float
    convergence: int
    fn_count: int
    gr_count: int


_STEPREDN = 0.2
_ACCTOL = 1e-4
_RELTEST = 10.0


def _num_grad(fn: Callable[[np.ndarray], float], p: np.ndarray, parscale: np.ndarray, ndeps: float) -> np.ndarray:
    """optim.c ``fmingr`` without bounds: central differences of step ``ndeps`` in the *scaled* parameters."""
    n = p.size
    df = np.empty(n)
    for i in range(n):
        x = p * parscale
        x[i] = (p[i] + ndeps) * parscale[i]
        v1 = fn(x)
        x[i] = (p[i] - ndeps) * parscale[i]
        v2 = fn(x)
        df[i] = (v1 - v2) / (2 * ndeps)
        if not math.isfinite(df[i]):
            raise ArimaFitError(f"non-finite finite-difference value [{i + 1}]")
    return df


def optim_bfgs(fn: Callable[[np.ndarray], float], par: Sequence[float], *, parscale: Sequence[float] | None = None,
               ndeps: float = 1e-3, maxit: int = 100, abstol: float = -math.inf,
               reltol: float = R_REL_TOL) -> OptimResult:
    """R's ``optim(par, fn, method = "BFGS", control = list(parscale, ndeps, maxit, abstol, reltol))``.

    Port of ``vmmin`` (src/appl/optim.c) with ``fnscale = 1`` and the default numerical gradient: the search runs in
    ``par / parscale`` and gradients are central differences with step ``ndeps`` in that scaled space. The order of
    the floating-point operations follows the C code (loops, not BLAS) so iterates agree with R to rounding.
    Raises :class:`ArimaFitError` where R's ``optim`` stops with an error (non-finite initial value or gradient).
    """
    p0 = np.asarray(par, dtype=float)
    n = p0.size
    ps = np.ones(n) if parscale is None else np.asarray(parscale, dtype=float)
    b = p0 / ps

    def f_scaled(bb: np.ndarray) -> float:
        return float(fn(bb * ps))

    def g_scaled(bb: np.ndarray) -> np.ndarray:
        return _num_grad(fn, bb, ps, ndeps)

    if maxit <= 0:
        return OptimResult(p0.copy(), f_scaled(b), 0, 0, 0)
    f = f_scaled(b)
    if not math.isfinite(f):
        raise ArimaFitError("initial value in 'vmmin' is not finite")
    fmin = f
    funcount = gradcount = 1
    g = g_scaled(b)
    it = 1
    ilast = gradcount
    B = np.zeros((n, n))
    count = 0
    t = np.zeros(n)
    X = np.zeros(n)
    c = np.zeros(n)
    while True:
        if ilast == gradcount:
            for i in range(n):
                for j in range(i):
                    B[i, j] = 0.0
                B[i, i] = 1.0
        for i in range(n):
            X[i] = b[i]
            c[i] = g[i]
        gradproj = 0.0
        for i in range(n):
            s = 0.0
            for j in range(i + 1):
                s -= B[i, j] * g[j]
            for j in range(i + 1, n):
                s -= B[j, i] * g[j]
            t[i] = s
            gradproj += s * g[i]
        if gradproj < 0.0:  # downhill
            steplength = 1.0
            accpoint = False
            while True:
                count = 0
                for i in range(n):
                    b[i] = X[i] + steplength * t[i]
                    if _RELTEST + X[i] == _RELTEST + b[i]:
                        count += 1
                if count < n:
                    f = f_scaled(b)
                    funcount += 1
                    accpoint = math.isfinite(f) and (f <= fmin + gradproj * steplength * _ACCTOL)
                    if not accpoint:
                        steplength *= _STEPREDN
                if count == n or accpoint:
                    break
            enough = (f > abstol) and abs(f - fmin) > reltol * (abs(fmin) + reltol)
            if not enough:
                count = n
                fmin = f
            if count < n:  # making progress
                fmin = f
                g = g_scaled(b)
                gradcount += 1
                it += 1
                D1 = 0.0
                for i in range(n):
                    t[i] = steplength * t[i]
                    c[i] = g[i] - c[i]
                    D1 += t[i] * c[i]
                if D1 > 0:
                    D2 = 0.0
                    for i in range(n):
                        s = 0.0
                        for j in range(i + 1):
                            s += B[i, j] * c[j]
                        for j in range(i + 1, n):
                            s += B[j, i] * c[j]
                        X[i] = s
                        D2 += s * c[i]
                    D2 = 1.0 + D2 / D1
                    for i in range(n):
                        for j in range(i + 1):
                            B[i, j] += (D2 * t[i] * t[j] - X[i] * t[j] - t[i] * X[j]) / D1
                else:  # D1 < 0
                    ilast = gradcount
            else:  # no progress
                if ilast < gradcount:
                    count = 0
                    ilast = gradcount
        else:  # uphill search
            count = 0
            if ilast == gradcount:
                count = n
            else:
                ilast = gradcount
        if it >= maxit:
            break
        if gradcount - ilast > 2 * n:
            ilast = gradcount  # periodic restart
        if not (count != n or ilast != gradcount):
            break
    return OptimResult(b * ps, fmin, 0 if it < maxit else 1, funcount, gradcount)


def optim_hessian(fn: Callable[[np.ndarray], float], par: Sequence[float], *, parscale: Sequence[float] | None = None,
                  ndeps: float = 1e-3) -> np.ndarray:
    """R's ``optimhess`` (``optim(..., hessian = TRUE)``): symmetrised differences of the numerical gradient."""
    p = np.asarray(par, dtype=float)
    n = p.size
    ps = np.ones(n) if parscale is None else np.asarray(parscale, dtype=float)
    dpar = p / ps
    H = np.empty((n, n))
    for i in range(n):
        eps = ndeps / ps[i]
        dpar[i] = dpar[i] + eps
        df1 = _num_grad(fn, dpar, ps, ndeps)
        dpar[i] = dpar[i] - 2 * eps
        df2 = _num_grad(fn, dpar, ps, ndeps)
        for j in range(n):
            H[i, j] = (df1[j] - df2[j]) / (2 * eps * ps[i] * ps[j])
        dpar[i] = dpar[i] + eps
    for i in range(n):
        for j in range(i):
            tmp = 0.5 * (H[i, j] + H[j, i])
            H[i, j] = H[j, i] = tmp
    return H


def _solve_is_regular(A: np.ndarray) -> bool:
    """True iff R's ``solve(A)`` would succeed (LU via dgesv, then ``rcond >= .Machine$double.eps``)."""
    A = np.asarray(A, dtype=float)
    if not np.all(np.isfinite(A)):
        return False
    lu, _piv, info = sla.lapack.dgetrf(A)
    if info > 0:
        return False
    anorm = float(np.abs(A).sum(axis=0).max())
    rcond, info = sla.lapack.dgecon(lu, anorm, norm="1")
    return bool(info == 0 and rcond >= EPS)


# --------------------------------------------------------------------------------------------------------------
# stats::arima for order (0, 0, q) with a mean: the part forecast::Arima(method = "CSS-ML") needs
# --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MAFit:
    """Result of :func:`fit_ma_mean` (``intercept`` is the h-step forecast of an MA(h-1) model)."""
    theta: np.ndarray
    intercept: float
    convergence: int
    method: str


def ma_invert(ma: Sequence[float]) -> np.ndarray:
    """``maInvert`` of stats::arima: reflect MA roots inside the unit circle."""
    ma = np.asarray(ma, dtype=float)
    q = ma.size
    nz = np.flatnonzero(np.concatenate(([1.0], ma)) != 0)
    q0 = int(nz.max())
    if q0 == 0:
        return ma
    roots = np.roots(np.concatenate((ma[:q0][::-1], [1.0])))  # polyroot(c(1, ma[1:q0]))
    inside = np.abs(roots) < 1
    if not inside.any():
        return ma
    if q0 == 1:
        return np.concatenate(([1.0 / ma[0]], np.zeros(q - q0)))
    roots = roots.astype(complex)
    roots[inside] = 1.0 / roots[inside]
    x = np.array([1.0 + 0j])
    for r in roots:
        x = np.concatenate((x, [0])) - np.concatenate(([0], x)) / r
    return np.concatenate((np.real(x[1:]), np.zeros(q - q0)))


def _ma_autocov(theta: np.ndarray) -> np.ndarray:
    """gamma_0..gamma_q of an MA(q) with unit innovation variance."""
    v = np.concatenate(([1.0], theta))
    q = theta.size
    return np.array([float(np.dot(v[: q + 1 - k], v[k:])) for k in range(q + 1)])


def _ml_objective(x: np.ndarray, theta: np.ndarray, mu: float) -> float:
    """R's ``armafn``: 0.5 * (log(ssq / nu) + sumlog / nu) of the exact Gaussian MA(q) likelihood.

    The Kalman filter that R runs is the innovations (Cholesky) factorisation of the banded Toeplitz covariance,
    so the same three sums are formed from a banded Cholesky factor: ``gain_i = L_ii^2``, ``resid_i^2 / gain_i =
    (L^{-1} z)_i^2``. As in ``ARIMA_Like``, observations with ``gain >= 1e4`` are left out of the sums. NaN entries
    of ``x`` are marginalised exactly (the Kalman update is skipped for them).
    """
    q = theta.size
    obs = np.flatnonzero(~np.isnan(x))
    m = obs.size
    z = x[obs] - mu
    gam = _ma_autocov(theta)
    ab = np.zeros((q + 1, m))
    if m == x.size:
        for k in range(min(q, m - 1) + 1):
            ab[k, :] = gam[k]
    else:
        gext = np.concatenate((gam, [0.0]))
        for k in range(min(q, m - 1) + 1):
            lag = obs[k:] - obs[: m - k]
            ab[k, : m - k] = gext[np.minimum(lag, q + 1)]
    try:
        cb = sla.cholesky_banded(ab, lower=True, check_finite=False)
    except (sla.LinAlgError, ValueError):
        return float(np.finfo(float).max)  # R: tryCatch(upARIMA) -> .Machine$double.xmax
    y2, info = sla.lapack.dtbtrs(cb, z.reshape(-1, 1), uplo="L", trans="N", diag="N")
    if info != 0:
        return float(np.finfo(float).max)
    y = y2[:, 0]
    gain = cb[0, :] ** 2
    keep = gain < 1e4
    nu = int(keep.sum())
    ssq = float(np.dot(y[keep], y[keep]))
    sumlog = float(np.sum(np.log(gain[keep])))
    if nu == 0 or ssq <= 0.0:
        return -math.inf if ssq <= 0.0 else math.nan
    return 0.5 * (math.log(ssq / nu) + sumlog / nu)


def _css_objective(x: np.ndarray, theta: np.ndarray, mu: float) -> float:
    """R's ``armaCSS``: 0.5 * log(mean squared conditional-sum-of-squares residual), ncond = 0."""
    w = x - mu
    if np.isnan(w).any():  # ARIMA_CSS skips NaN residuals but they propagate through the recursion
        q = theta.size
        resid = np.zeros(w.size)
        ssq, nu = 0.0, 0
        for l in range(w.size):
            tmp = w[l]
            for j in range(min(l, q)):
                tmp -= theta[j] * resid[l - j - 1]
            resid[l] = tmp
            if not math.isnan(tmp):
                nu += 1
                ssq += tmp * tmp
        res = ssq / nu if nu else math.nan
    else:
        resid = lfilter([1.0], np.concatenate(([1.0], theta)), w)
        res = float(np.dot(resid, resid)) / w.size
    if res > 0.0:
        return 0.5 * math.log(res)
    return -math.inf if res == 0.0 else math.nan


def fit_ma_mean(x: Sequence[float], q: int, method: str = "CSS-ML") -> MAFit:
    """``stats::arima(x, order = c(0, 0, q), include.mean = TRUE, method = method)`` -> MA coefficients and mean.

    ``method``: ``"CSS-ML"`` (``forecast::Arima`` default and the package's ``ma_method`` default), ``"CSS"`` or
    ``"ML"``. As in R, ``"CSS-ML"`` silently becomes ``"ML"`` when ``x`` has NaN. Mirrors the R flow: initial values
    ``(0, ..., 0, mean)``, ``parscale = (1, ..., 1, 10 * se(mean))``, CSS stage with BFGS (result used only if
    ``convergence == 0``), MA inversion, ML stage with BFGS, MA inversion of the result, then the Hessian-based
    ``solve()`` of the covariance (whose failure aborts the R fit, hence raises here).
    """
    if q < 1:
        raise ValueError("q must be >= 1")
    if method not in ("CSS-ML", "CSS", "ML"):
        raise ValueError(f"unknown method {method!r}")
    x = np.asarray(x, dtype=float).ravel()
    if method == "CSS-ML" and np.isnan(x).any():
        method = "ML"
    xo = x[~np.isnan(x)]
    n_used = xo.size
    if n_used < 2:
        raise ArimaFitError("too few non-missing observations")
    mean0 = float(xo.mean())
    ses = float(xo.std(ddof=1) / math.sqrt(n_used))  # summary(lm(x ~ 1))$coefficients[, 2]
    if not (math.isfinite(ses) and ses > 0.0):
        raise ArimaFitError("degenerate series: zero or non-finite standard error of the mean")
    parscale = np.concatenate((np.ones(q), [10.0 * ses]))
    init = np.concatenate((np.zeros(q), [mean0]))

    def css_fn(p: np.ndarray) -> float:
        return _css_objective(x, p[:q], float(p[q]))

    def ml_fn(p: np.ndarray) -> float:
        return _ml_objective(x, p[:q], float(p[q]))

    if method == "CSS":
        res = optim_bfgs(css_fn, init, parscale=parscale)
        H = optim_hessian(css_fn, res.par, parscale=parscale)
        if not _solve_is_regular(H * n_used):
            raise ArimaFitError("system is computationally singular (CSS Hessian)")
        return MAFit(res.par[:q].copy(), float(res.par[q]), res.convergence, method)
    if method == "CSS-ML":
        res = optim_bfgs(css_fn, init, parscale=parscale)
        if res.convergence == 0:
            init = res.par.copy()
    init[:q] = ma_invert(init[:q])
    res = optim_bfgs(ml_fn, init, parscale=parscale)
    coef = res.par.copy()
    coef[:q] = ma_invert(coef[:q])
    H = optim_hessian(ml_fn, coef, parscale=parscale)
    if not _solve_is_regular(H * n_used):
        raise ArimaFitError("system is computationally singular (ML Hessian)")
    return MAFit(coef[:q].copy(), float(coef[q]), res.convergence, method)


# --------------------------------------------------------------------------------------------------------------
# Building blocks of the trackers
# --------------------------------------------------------------------------------------------------------------
def mytan(x: float) -> float:
    """R ``mytan``: tan clamped to +-Inf outside (-pi/2, pi/2). NaN raises, as ``if (NA)`` does in R."""
    if math.isnan(x):
        raise ValueError("mytan(NaN): the R package fails here ('missing value where TRUE/FALSE needed')")
    if x >= math.pi / 2:
        return math.inf
    if x <= -math.pi / 2:
        return -math.inf
    return math.tan(x)


def saturation_fn_log(x: float, t: float, Csat: float, KI: float) -> float:
    """R ``saturation_fn_log(x, t, Csat, KI) = KI * tan(x * log(t) / (Csat * t))`` (0 when ``KI == 0``)."""
    if KI == 0:
        return 0.0
    return KI * mytan(x * math.log(t) / (Csat * t))


def default_csat(Tg: float, delta: float = 0.01) -> float:
    """R default ``Csat = 2/pi * (ceiling(log(Tg) * delta) - 1/log(Tg))``."""
    return 2 / math.pi * (math.ceil(math.log(Tg) * delta) - 1 / math.log(Tg))


def learning_rate(window: np.ndarray, lr: float) -> float:
    """R learning-rate rule: ``lr`` if the window has at most one element else ``lr * (max - min)`` (NaN ignored)."""
    window = np.asarray(window, dtype=float)
    if window.size <= 1:
        return lr
    return lr * (float(np.nanmax(window)) - float(np.nanmin(window)))


def tracker_step(qts_prev: np.ndarray | float, indicator: np.ndarray | float, lr_t: float,
                 alpha_half: np.ndarray | float) -> np.ndarray | float:
    """One step of the tracker recursion ``qts_{t+h} = qts_{t+h-1} + lr_t * (1{miss_t} - alpha / 2)``."""
    return qts_prev + lr_t * (indicator - alpha_half)


def weighted_quantile_type1(values: np.ndarray, probs: np.ndarray | float) -> np.ndarray:
    """``ggdist::weighted_quantile(x, probs, type = 1, na.rm = TRUE)`` with equal weights.

    The type-1 step function ``stepfun(cumsum(w), c(x, x[n]), right = TRUE)``; probs outside [0, 1] are allowed
    (below the first knot -> min, above the last -> max, which is +Inf when ``Inf`` was appended).
    """
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    p = np.asarray(probs, dtype=float)
    if x.size == 0:
        return np.full(p.shape, np.nan)
    if x.size == 1:
        return np.full(p.shape, x[0])
    x = np.sort(x, kind="stable")
    n = x.size
    w = 1.0 / n
    F = np.arange(1, n + 1) * w  # R: cumsum(rep(1, n) / n) accumulated in long double
    ycat = np.concatenate((x, x[-1:]))
    idx = np.searchsorted(F, p, side="left")  # number of knots strictly below p
    out = ycat[idx]
    return np.where(np.isnan(p), np.nan, out)


def cv_matrices(y: np.ndarray, forecasts: np.ndarray, *, initial: int, forward: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """``(MEAN, ERROR)`` exactly as ``conformalForecast::cvforecast`` lays them out (0-based, NaN-padded).

    ``y``: series of length n. ``forecasts[o, h-1]``: h-step forecast of ``y[o + h]`` issued after observing
    ``y[0..o]``; only rows ``o >= initial - 1`` (R: ``initial`` is the 1-based first origin) are used, rows are
    produced up to ``o = n - 1`` (``forward=True``) or ``n - 2``. Returns ``MEAN`` with ``n + H - initial`` rows
    (``n + H - 1 - initial`` if not ``forward``) and ``ERROR`` with ``n - initial`` rows; row ``j`` is target
    ``y[initial + j]``: ``MEAN[j, h-1]`` is the h-step forecast for it (issued at origin ``initial + j - h``).
    """
    y = np.asarray(y, dtype=float)
    F = np.asarray(forecasts, dtype=float)
    n, H = y.size, F.shape[1]
    N = n + H if forward else n + H - 1
    last_origin = n - 1 if forward else n - 2
    pf = np.full((N, H), np.nan)
    err = np.full((N, H), np.nan)
    for o in range(initial - 1, last_origin + 1):
        pf[o, :] = F[o, :]
        for h in range(1, H + 1):
            if o + h < n:
                err[o, h - 1] = y[o + h] - pf[o, h - 1]
    n_mean = N - initial
    n_err = n - initial
    mean = np.full((n_mean, H), np.nan)
    errm = np.full((n_err, H), np.nan)
    for h in range(1, H + 1):
        for j in range(n_mean):
            r = initial + j - h
            if 0 <= r < N:
                mean[j, h - 1] = pf[r, h - 1]
        for j in range(n_err):
            r = initial + j - h
            if 0 <= r < N:
                errm[j, h - 1] = err[r, h - 1]
    return mean, errm


# --------------------------------------------------------------------------------------------------------------
# Shared validation / bookkeeping
# --------------------------------------------------------------------------------------------------------------
def _prep(errors: np.ndarray, means: np.ndarray, alpha: Sequence[float] | float, ncal: int, forward: bool
          ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int]:
    E = np.array(errors, dtype=float, copy=True)
    M = np.array(means, dtype=float, copy=True)
    if E.ndim != 2 or M.ndim != 2 or E.shape[1] != M.shape[1]:
        raise ValueError("errors and means must be 2-D with the same number of horizon columns")
    a = np.atleast_1d(np.asarray(alpha, dtype=float))
    if np.any(a >= 1) or np.any(a <= 0):
        raise ValueError("alpha should be in (0, 1)")
    a = np.sort(a)[::-1]  # R: sort(alpha, decreasing = TRUE) -> levels increase
    H = E.shape[1]
    if ncal < 10:
        raise ValueError("Length of calibration period should at least be 10")
    t_last = E.shape[0] - (0 if forward else 1)
    if ncal + H - 1 > t_last:
        raise ValueError(f"`ncal` is too large: `ncal + h - 1` must not exceed {t_last} for h = {H}")
    if M.shape[0] < t_last + H:
        raise ValueError(f"means needs at least {t_last + H} rows (errors rows + horizons - !forward), got {M.shape[0]}")
    return E, M, a, H, t_last, M.shape[0]


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x))


class _Base:
    """Row-sequential driver shared by the three methods (rows must be fed in order 0, 1, 2, ...)."""

    def __init__(self) -> None:
        self._next = 0
        self.alpha: np.ndarray
        self.horizon: int
        self.t_last: int
        self.lower: np.ndarray  # (nlev, n_rows, H) NaN until emitted
        self.upper: np.ndarray

    @property
    def level(self) -> np.ndarray:
        """Coverage levels in percent, ``100 * (1 - alpha)``, ascending (R's ``level``)."""
        return 100.0 * (1.0 - self.alpha)

    def _step_row(self, tr: int, h: int) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def update(self, t: int) -> None:
        """Consume ``errors[t, :]`` and issue the bounds for targets ``t+1 .. t+H`` (reads no row after ``t``)."""
        if t != self._next:
            raise ValueError(f"rows must be supplied in order: expected {self._next}, got {t}")
        tr = t + 1  # R's 1-based row
        if tr > self.t_last:
            raise IndexError(f"row {t} is beyond the last usable error row {self.t_last - 1}")
        for h in range(1, self.horizon + 1):
            if tr >= h:
                self._step_row(tr, h)
        self._next += 1

    def predict(self, t: int) -> dict[str, np.ndarray]:
        """Bounds issued at origin ``t`` (after ``update(t)``): arrays ``(n_levels, H)`` for targets ``t + h``."""
        if t >= self._next:
            raise ValueError(f"update({t}) has not been called yet")
        hs = np.arange(1, self.horizon + 1)
        return {"lower": self.lower[:, t + hs, hs - 1], "upper": self.upper[:, t + hs, hs - 1]}

    def run(self) -> _Base:
        """Feed every remaining usable row."""
        for t in range(self._next, self.t_last):
            self.update(t)
        return self


# --------------------------------------------------------------------------------------------------------------
# AcMCP / MPI
# --------------------------------------------------------------------------------------------------------------
def _ols_predict(X: np.ndarray, y: np.ndarray, xnew: np.ndarray, tol: float = 1e-7) -> float:
    """``predict(lm(y ~ X), newdata = xnew)`` with R's rank handling: columns whose residual norm falls below
    ``tol`` times their own norm (LINPACK ``dqrdc2``, in column order, intercept first) are aliased and get no
    coefficient. Rows with NaN are dropped (``na.omit``)."""
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    A = np.column_stack((np.ones(int(ok.sum())), X[ok]))
    yy = y[ok]
    if A.shape[0] == 0:
        raise ArimaFitError("0 (non-NA) cases")
    keep: list[int] = []
    basis: list[np.ndarray] = []
    for j in range(A.shape[1]):
        v = A[:, j].copy()
        n0 = float(np.linalg.norm(v))
        for _ in range(2):  # re-orthogonalise once for stability
            for qv in basis:
                v -= float(qv @ v) * qv
        nrm = float(np.linalg.norm(v))
        if n0 > 0.0 and nrm >= tol * n0:
            basis.append(v / nrm)
            keep.append(j)
    beta = np.zeros(A.shape[1])
    if keep:
        sol = np.linalg.lstsq(A[:, keep], yy, rcond=None)[0]
        beta[keep] = sol
    return float(beta[0] + np.dot(beta[1:], xnew))


class AcMCP(_Base):
    """``conformalForecast::acmcp`` (multi-step conformal with a PID-style tracker, saturated integrator and the
    MA/regression scorecaster). See the module docstring for the conventions and reproduced quirks.

    Parameters mirror R: ``alpha`` (miss probability of the *two-sided* band; each tail targets ``alpha / 2``),
    ``ncal`` (>= 10), ``rolling``, ``integrate``, ``scorecast``, ``lr``, ``Tg`` (default ``nrow(errors)``),
    ``delta``, ``Csat``, ``KI`` (default ``max |errors|`` over *all* rows -- look-ahead, pass it explicitly online),
    ``ma_method`` (``"CSS-ML"`` | ``"CSS"``), ``forward``. ``regressor_origin`` selects the index of the
    shorter-horizon scorecasts fed to the regression: ``"package"`` (reference behaviour) or ``"current"``
    (paper's Eq. 8; non-reference, untested against R).
    """

    def __init__(self, errors: np.ndarray, means: np.ndarray, alpha: Sequence[float] | float, *, ncal: int = 10,
                 rolling: bool = False, integrate: bool = True, scorecast: bool = True, lr: float = 0.1,
                 Tg: float | None = None, delta: float = 0.01, Csat: float | None = None, KI: float | None = None,
                 ma_method: str = "CSS-ML", forward: bool = True, regressor_origin: str = "package") -> None:
        super().__init__()
        E, M, a, H, t_last, n_m = _prep(errors, means, alpha, ncal, forward)
        if ma_method not in ("CSS-ML", "CSS"):
            raise ValueError("ma_method must be 'CSS-ML' or 'CSS'")
        if regressor_origin not in ("package", "current"):
            raise ValueError("regressor_origin must be 'package' or 'current'")
        if not _is_number(lr) or lr <= 0:
            raise ValueError("`lr` should be a positive number")
        if KI is None:
            KI = float(np.nanmax(np.abs(E)))
        if not _is_number(KI) or KI < 0:
            raise ValueError("`KI` should be a non-negative number")
        self.Tg = float(E.shape[0] if Tg is None else Tg)
        self.delta = float(delta)
        if Csat is None:
            if not _is_number(self.Tg) or self.Tg <= 1:
                raise ValueError("`Tg` should be a number greater than 1")
            if not _is_number(delta) or delta <= 0 or delta >= 1:
                raise ValueError("`delta` should be in (0, 1)")
            Csat = default_csat(self.Tg, self.delta)
        if not _is_number(Csat) or Csat <= 0:
            raise ValueError("`Csat` should be a positive number")
        self.errors, self.means = E, M
        self.alpha, self.horizon, self.t_last, self.n_rows = a, H, t_last, n_m
        self.ncal, self.rolling, self.integrate, self.scorecast = int(ncal), bool(rolling), bool(integrate), bool(scorecast)
        self.lr, self.Csat, self.KI = float(lr), float(Csat), float(KI)
        self.ma_method, self.regressor_origin = ma_method, regressor_origin
        nl = a.size
        R1 = n_m + 1  # 1-based row r lives at index r (index 0 unused), as in the R code
        self._half = a / 2
        self._qts_lo = np.zeros((R1, H, nl))
        self._qts_up = np.zeros((R1, H, nl))
        self._qs_lo = np.zeros((R1, H, nl))
        self._qs_up = np.zeros((R1, H, nl))
        self._errt_lo = np.full((R1, H, nl), np.nan)
        self._errt_up = np.full((R1, H, nl), np.nan)
        self._integ_lo = np.full((R1, H, nl), np.nan)
        self._integ_up = np.full((R1, H, nl), np.nan)
        self._lr_mat = np.full((R1, H), np.nan)
        self._sc_lo = np.full((R1, H), np.nan)
        self._sc_up = np.full((R1, H), np.nan)
        self._cnt_lo = np.zeros((H, nl))  # running sum of the miss indicators since row h (integrator argument)
        self._cnt_up = np.zeros((H, nl))
        self._run_min = np.full(H, np.inf)
        self._run_max = np.full(H, -np.inf)
        self._lower = np.full((R1, H, nl), np.nan)
        self._upper = np.full((R1, H, nl), np.nan)
        self.n_scorecast_failures = 0
        self.scorecast_errors: list[tuple[int, int, str]] = []

    # views in the public (level, row, horizon) layout, 0-based rows
    @property
    def lower(self) -> np.ndarray:  # type: ignore[override]
        return np.moveaxis(self._lower[1:], 2, 0)

    @property
    def upper(self) -> np.ndarray:  # type: ignore[override]
        return np.moveaxis(self._upper[1:], 2, 0)

    def diagnostics(self) -> dict[str, np.ndarray]:
        """Internal matrices (0-based rows), named as in the R object's ``model`` slot."""
        mv = lambda a: np.moveaxis(a[1:], 2, 0)  # noqa: E731
        return {"lr_update": self._lr_mat[1:], "scorecaster_lower": self._sc_lo[1:], "scorecaster_upper": self._sc_up[1:],
                "integrator_lower": mv(self._integ_lo), "integrator_upper": mv(self._integ_up),
                "qts_lower": mv(self._qts_lo), "qts_upper": mv(self._qts_up),
                "qs_lower": mv(self._qs_lo), "qs_upper": mv(self._qs_up)}

    # ---- scorecaster --------------------------------------------------------------------------------------
    def _scorecast(self, tr: int, h: int, errs: np.ndarray) -> float:
        """The package's scorecast for the bound of row ``tr + h`` (NaN = failed, contributes 0)."""
        if h == 1:
            return float(np.mean(errs)) if errs.size else math.nan
        if self.regressor_origin == "package":
            inputs = np.array([self._sc_up[tr - h + 1 + j, j - 1] for j in range(1, h)])
        else:
            inputs = np.array([self._sc_up[tr + j, j - 1] for j in range(1, h)])
        if not np.all(np.isfinite(inputs)):
            return math.nan
        try:
            ma_mean = fit_ma_mean(errs, h - 1, self.ma_method).intercept
            cols = []
            for j in range(1, h + 1):
                s = j if not self.rolling else tr - self.ncal + 1 - h + j
                cols.append(self.errors[s - 1: tr - h + j, j - 1])  # R rows s..(tr - h + j)
            V = np.column_stack(cols)
            lr_mean = _ols_predict(V[:, : h - 1], V[:, h - 1], inputs)
        except (ArimaFitError, np.linalg.LinAlgError, ValueError, FloatingPointError, sla.LinAlgError) as exc:
            self.scorecast_errors.append((tr, h, f"{type(exc).__name__}: {exc}"))
            return math.nan
        score = (ma_mean + lr_mean) / 2
        return score if math.isfinite(score) else math.nan

    # ---- one (row, horizon) step: the body of the R loop ----------------------------------------------------
    def _step_row(self, tr: int, h: int) -> None:
        e = self.errors[tr - 1, h - 1]
        if not math.isfinite(e):
            raise ValueError(f"non-finite error at row {tr - 1}, horizon {h}: the reference implementation fails here")
        half = self._half
        start = h if not self.rolling else max(tr - self.ncal + 1, h)
        errs = self.errors[start - 1: tr, h - 1]
        self._errt_lo[tr, h - 1] = (-e) > self._qs_lo[tr, h - 1]
        self._errt_up[tr, h - 1] = e > self._qs_up[tr, h - 1]
        if self.rolling:
            lr_t = learning_rate(errs, self.lr)
        else:  # expanding window: running extrema of rows h..tr (max/min are exact, so identical to R)
            self._run_min[h - 1] = min(self._run_min[h - 1], e)
            self._run_max[h - 1] = max(self._run_max[h - 1], e)
            lr_t = self.lr if errs.size <= 1 else self.lr * (self._run_max[h - 1] - self._run_min[h - 1])
        self._lr_mat[tr, h - 1] = lr_t
        r = tr + h
        self._qts_lo[r, h - 1] = tracker_step(self._qts_lo[r - 1, h - 1], self._errt_lo[tr, h - 1], lr_t, half)
        self._qts_up[r, h - 1] = tracker_step(self._qts_up[r - 1, h - 1], self._errt_up[tr, h - 1], lr_t, half)
        if self.integrate:
            m = tr - h + 1
            self._cnt_lo[h - 1] += self._errt_lo[tr, h - 1]
            self._cnt_up[h - 1] += self._errt_up[tr, h - 1]
            if m == 1:
                self._integ_lo[r, h - 1] = 0.0
                self._integ_up[r, h - 1] = 0.0
            else:
                arg_lo = self._cnt_lo[h - 1] - m * self.alpha / 2
                arg_up = self._cnt_up[h - 1] - m * self.alpha / 2
                self._integ_lo[r, h - 1] = [saturation_fn_log(v, m, self.Csat, self.KI) for v in arg_lo]
                self._integ_up[r, h - 1] = [saturation_fn_log(v, m, self.Csat, self.KI) for v in arg_up]
        do_sc = self.scorecast and tr >= self.ncal + h - 1
        if do_sc:
            score = self._scorecast(tr, h, errs)
            if math.isfinite(score):
                self._sc_lo[r, h - 1] = -score
                self._sc_up[r, h - 1] = score
            else:
                self.n_scorecast_failures += 1
        integ_lo = self._integ_lo[r, h - 1] if self.integrate else 0.0
        integ_up = self._integ_up[r, h - 1] if self.integrate else 0.0
        sc_lo = 0.0 if (not do_sc or math.isnan(self._sc_lo[r, h - 1])) else self._sc_lo[r, h - 1]
        sc_up = 0.0 if (not do_sc or math.isnan(self._sc_up[r, h - 1])) else self._sc_up[r, h - 1]
        self._qs_lo[r, h - 1] = self._qts_lo[r, h - 1] + integ_lo + sc_lo
        self._qs_up[r, h - 1] = self._qts_up[r, h - 1] + integ_up + sc_up
        if tr >= self.ncal + h - 1:
            pf = self.means[r - 1, h - 1]
            self._lower[r, h - 1] = pf - self._qs_lo[r, h - 1]
            self._upper[r, h - 1] = pf + self._qs_up[r, h - 1]


class MPI(AcMCP):
    """``pid(scorecast = FALSE)``: trackers + saturated integrator, no scorecaster (multi-step PID, 'MPI')."""

    def __init__(self, errors: np.ndarray, means: np.ndarray, alpha: Sequence[float] | float, **kw: Any) -> None:
        kw.pop("scorecast", None)
        super().__init__(errors, means, alpha, scorecast=False, **kw)


# --------------------------------------------------------------------------------------------------------------
# MACP = acp()
# --------------------------------------------------------------------------------------------------------------
class MACP(_Base):
    """``conformalForecast::acp`` with ``symmetric = FALSE`` (multi-step ACI on the empirical error quantiles).

    For each horizon and tail the miscoverage level ``alpha_t`` starts at ``alpha / 2`` and moves by
    ``gamma * (alpha / 2 - 1{miss})`` once the miss of the bound issued ``h`` steps earlier is observed (so the
    update is delayed by the horizon); the bound is the type-1 empirical quantile at ``1 - alpha_t`` of
    ``{error history} U {Inf}`` (``ggdist::weighted_quantile``). ``alpha_t >= 1`` / ``<= 0`` force a miss / hit.
    Only ``quantiletype = 1`` (the package default) is ported.
    """

    def __init__(self, errors: np.ndarray, means: np.ndarray, alpha: Sequence[float] | float, *, gamma: float = 0.005,
                 ncal: int = 10, rolling: bool = False, quantiletype: int = 1, forward: bool = True) -> None:
        super().__init__()
        if gamma <= 0:
            raise ValueError("the step size parameter gamma should be positive")
        if quantiletype != 1:
            raise NotImplementedError("only quantiletype = 1 (the package default) is ported")
        E, M, a, H, t_last, n_m = _prep(errors, means, alpha, ncal, forward)
        self.errors, self.means = E, M
        self.alpha, self.horizon, self.t_last, self.n_rows = a, H, t_last, n_m
        self.gamma, self.ncal, self.rolling = float(gamma), int(ncal), bool(rolling)
        nl, R1 = a.size, n_m + 1
        self._half = a / 2
        shp = (R1, H, nl)
        self._al_lo = np.full(shp, np.nan)
        self._al_up = np.full(shp, np.nan)
        self._q_lo = np.full(shp, np.nan)
        self._q_up = np.full(shp, np.nan)
        self._lower = np.full(shp, np.nan)
        self._upper = np.full(shp, np.nan)

    @property
    def lower(self) -> np.ndarray:  # type: ignore[override]
        return np.moveaxis(self._lower[1:], 2, 0)

    @property
    def upper(self) -> np.ndarray:  # type: ignore[override]
        return np.moveaxis(self._upper[1:], 2, 0)

    def diagnostics(self) -> dict[str, np.ndarray]:
        mv = lambda a: np.moveaxis(a[1:], 2, 0)  # noqa: E731
        return {"alpha_lower": mv(self._al_lo), "alpha_upper": mv(self._al_up), "q_lower": mv(self._q_lo), "q_upper": mv(self._q_up)}

    @staticmethod
    def _miss_indicator(score: float, q: np.ndarray, alpha_t: np.ndarray) -> np.ndarray:
        """R: ``errt <- score > q`` (NA if either is NA), then ``alpha_t >= 1`` forces TRUE and ``<= 0`` forces FALSE."""
        with np.errstate(invalid="ignore"):
            ind = np.where(np.isnan(q) | np.isnan(score), np.nan, (score > q).astype(float))
            ind = np.where(alpha_t >= 1, 1.0, ind)
            ind = np.where(alpha_t <= 0, 0.0, ind)
        return ind

    def _step_row(self, tr: int, h: int) -> None:
        first_row = self.ncal + h - 1
        if tr < first_row:
            return  # acp only starts at t = ncal + h - 1
        half = self._half
        r = tr + h
        if tr == first_row:
            self._al_lo[r, h - 1] = half
            self._al_up[r, h - 1] = half
        else:
            # the R loop does this at the end of iteration tr - 1: alpha_t for row r from the error observed at row tr
            e = self.errors[tr - 1, h - 1]
            ind_lo = self._miss_indicator(-e, self._q_lo[tr, h - 1], self._al_lo[tr, h - 1])
            ind_up = self._miss_indicator(e, self._q_up[tr, h - 1], self._al_up[tr, h - 1])
            if np.isnan(ind_lo).any() or np.isnan(ind_up).any():
                self._al_lo[r, h - 1] = self._al_lo[r - 1, h - 1]
                self._al_up[r, h - 1] = self._al_up[r - 1, h - 1]
            else:
                self._al_lo[r, h - 1] = self._al_lo[r - 1, h - 1] + self.gamma * (half - ind_lo)
                self._al_up[r, h - 1] = self._al_up[r - 1, h - 1] + self.gamma * (half - ind_up)
        lo = tr - self.ncal if self.rolling else 0
        errs = self.errors[lo:tr, h - 1]
        self._q_lo[r, h - 1] = weighted_quantile_type1(np.concatenate((-errs, [np.inf])), 1.0 - self._al_lo[r, h - 1])
        self._q_up[r, h - 1] = weighted_quantile_type1(np.concatenate((errs, [np.inf])), 1.0 - self._al_up[r, h - 1])
        pf = self.means[r - 1, h - 1]
        self._lower[r, h - 1] = pf - self._q_lo[r, h - 1]
        self._upper[r, h - 1] = pf + self._q_up[r, h - 1]


# --------------------------------------------------------------------------------------------------------------
# Functional entry points
# --------------------------------------------------------------------------------------------------------------
def _pack(m: _Base, with_diag: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"lower": m.lower.copy(), "upper": m.upper.copy(), "alpha": m.alpha.copy(), "level": m.level.copy()}
    if with_diag:
        out["diagnostics"] = {k: v.copy() for k, v in m.diagnostics().items()}  # type: ignore[attr-defined]
    return out


def run_acmcp(errors: np.ndarray, means: np.ndarray, alpha: Sequence[float] | float, **params: Any) -> dict[str, Any]:
    """Run :class:`AcMCP` over all rows. Returns ``lower``/``upper`` of shape ``(n_levels, n_mean_rows, H)``
    (levels ascending = ``alpha`` descending, as R), ``alpha``, ``level`` (percent), ``diagnostics`` and the
    number of failed scorecasts."""
    m = AcMCP(errors, means, alpha, **params).run()
    out = _pack(m, True)
    out["n_scorecast_failures"] = m.n_scorecast_failures
    return out


def run_mpi(errors: np.ndarray, means: np.ndarray, alpha: Sequence[float] | float, **params: Any) -> dict[str, Any]:
    """Run :class:`MPI` (``pid(scorecast = FALSE)``); same return layout as :func:`run_acmcp`."""
    m = MPI(errors, means, alpha, **params).run()
    return _pack(m, True)


def run_macp(errors: np.ndarray, means: np.ndarray, alpha: Sequence[float] | float, **params: Any) -> dict[str, Any]:
    """Run :class:`MACP` (``acp()``); same return layout as :func:`run_acmcp`."""
    m = MACP(errors, means, alpha, **params).run()
    return _pack(m, True)


def one_sided_upper(errors: np.ndarray, means: np.ndarray, levels: Sequence[float] | float, *,
                    method: str = "acmcp", **params: Any) -> dict[float, np.ndarray]:
    """Upper bounds at one-sided coverage ``levels`` (e.g. 0.90, 0.95): runs the method with ``alpha' = 2 (1 - level)``
    so that the upper tracker targets the miss rate ``alpha' / 2 = 1 - level``, and keeps ``UPPER`` only.

    Returns ``{level: array (n_mean_rows, H)}`` (NaN where no bound is emitted yet). ``method`` is ``"acmcp"``,
    ``"macp"`` or ``"mpi"``. Pass ``KI`` (and ideally ``Tg``) explicitly: the package default ``KI = max |errors|``
    uses every row, including ones after the current origin, and this function warns when it is left unset
    for the PID-type methods.
    """
    lv = np.atleast_1d(np.asarray(levels, dtype=float))
    if np.any(lv <= 0.5) or np.any(lv >= 1):
        raise ValueError("one-sided levels must lie in (0.5, 1) so that alpha' = 2 (1 - level) is in (0, 1)")
    alphas = 2.0 * (1.0 - lv)
    key = method.lower()
    if key in ("acmcp", "mpi") and params.get("KI") is None:
        warnings.warn("KI not given: the package default max|errors| over ALL rows looks ahead of the current "
                      "origin; pass KI (and Tg) from information available at the start of the run", UserWarning,
                      stacklevel=2)
    runner = {"acmcp": run_acmcp, "mpi": run_mpi, "macp": run_macp}[key]
    res = runner(errors, means, alphas, **params)
    out: dict[float, np.ndarray] = {}
    for lvl, a in zip(lv, alphas, strict=True):
        i = int(np.argmin(np.abs(res["alpha"] - a)))
        out[float(lvl)] = res["upper"][i]
    return out
