"""Deterministic worst case for (i): constant score sigma, theta0 = sigma - eps, K+1 forecasts pending
at the first credit all miss -> theta = sigma - eps + (K+1) eta (1-alpha). Ratio -> 1 as eps -> 0."""
import math, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "src"))  # repo src/
from evf.calibration import EarlyFeedbackCalibrator

for H, s in [(72, 12), (288, 12), (10, 4)]:
    for integ in ("delayed", "when_known"):
        alpha, eta, eps = 0.1, 0.2, 1e-6
        K = math.ceil(H / s) - 1
        xk = 1e-6                                   # constant increments -> Y_i = H*xk for all i
        b = math.log(H * xk) - 3.0                  # s_i = log Y_i - b = +3 for every forecast
        sigma = 3.0
        cal = EarlyFeedbackCalibrator(alpha=alpha, horizon=H, eta=eta, integrator=integ,
                                      correction="none", theta0=sigma - eps)
        n_or = 2 * (K + 1) + 5
        origins = [i * s for i in range(1, n_or + 1)]
        traces = [cal.theta]
        oc = cal._credit
        def rc(f, a):
            oc(f, a); traces.append(cal.theta)
        cal._credit = rc
        oi = 0
        for k in range(origins[-1] + H + 1):
            cal.observe_bar(k, xk)
            while oi < len(origins) and origins[oi] == k:
                cal.issue(k, b); oi += 1
        fc = cal.forecasts
        B = max(abs(math.log(f.partial) - f.base_log_upper) for f in fc)
        UB = B + (K + 1) * eta * (1 - alpha)
        tmax = max(traces + [f.theta for f in fc])
        print(f"H={H} s={s} K={K} {integ:10s} B={B:.6f} theta0={sigma-eps:.6f} theta_max={tmax:.6f} "
              f"UB={UB:.6f} ratio={tmax/UB:.8f} viol={tmax > UB + 1e-9} "
              f"first {K+1} errs={[f.err for f in fc[:K+1]]} next errs={[f.err for f in fc[K+1:K+4]]}")
