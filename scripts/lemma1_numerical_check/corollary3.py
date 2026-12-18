"""Corollary 3: with H = s (K = 0) delayed == when_known bounds; resolved == naive == gated(tau=0)."""
import sys
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "src"))  # repo src/
from harness import gen_x, gen_base
from evf.calibration import run_series

bad = 0; n = 0
for dgp in ["random", "heavy", "shift_up", "shift_down", "alternating", "spiky"]:
    for base in ["const", "const_low", "rolling", "noisy"]:
        for seed in range(3):
            for H, s in [(12, 12), (4, 4)]:
                for eta in (0.05, 1.0):
                    rng = np.random.default_rng(seed)
                    nb = s * 200 + H + 2
                    x = gen_x(dgp, nb, rng)
                    o = np.arange(s, s * 200 + 1, s)
                    b = gen_base(base, x, o, H, rng)
                    def U(**kw):
                        return np.array([f.upper for f in run_series(x, o, b, alpha=0.1, horizon=H, eta=eta,
                                                                     window=24, **kw).forecasts])
                    a = np.allclose(U(integrator="delayed", correction="none"), U(integrator="when_known", correction="none"))
                    r = U(integrator="delayed", correction="resolved")
                    c = (np.allclose(r, U(integrator="delayed", correction="naive"))
                         and np.allclose(r, U(integrator="delayed", correction="gated", tau=0.0)))
                    n += 1; bad += (not a) or (not c)
print(f"Corollary 3 identity checks: {n} settings, {bad} failures")
