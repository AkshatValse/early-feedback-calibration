"""Sweep driver. Usage: sweep.py full|sample OUT.jsonl [n_sample]"""
import itertools
import json
import random
import sys

from harness import Cfg, run_config

INTEGRATORS = ["delayed", "when_known"]
CORRS = [("none", 0.0), ("resolved", 0.0), ("naive", 0.0), ("gated", 0.0), ("gated", 0.02), ("expected", 0.0)]
CMAX = [0.1, 1.0]
ETA = [0.01, 0.2, 1.0]
WIN = [5, 24]
HS = [(12, 12), (36, 12), (72, 12), (288, 12), (10, 4)]
THETA0 = [0.0, 2.0, -2.0]
DGPS = ["random", "heavy", "shift_up", "shift_down", "alternating", "spiky"]
BASES = ["const", "const_low", "const_high", "rolling", "noisy"]
ALPHAS = [0.05, 0.1, 0.5]


def grid():
    for integ, (corr, tau), cmax, eta, win, (H, s), th0 in itertools.product(
            INTEGRATORS, CORRS, CMAX, ETA, WIN, HS, THETA0):
        yield integ, corr, tau, cmax, eta, win, H, s, th0


def emit(fh, cfg):
    r = run_config(cfg)
    d = r.__dict__.copy()
    # make json-safe
    for k, v in list(d.items()):
        if hasattr(v, "item"):
            d[k] = v.item()
    fh.write(json.dumps(d) + "\n")
    fh.flush()
    return r


def main():
    mode, out = sys.argv[1], sys.argv[2]
    n = 0
    with open(out, "w") as fh:
        if mode == "full":
            # full factorial on a few (dgp, base, alpha, seed) cells
            cells = [("shift_up", "const", 0.1, 11), ("shift_down", "const", 0.1, 12),
                     ("heavy", "const_low", 0.05, 13), ("alternating", "rolling", 0.5, 14),
                     ("spiky", "const_high", 0.1, 15), ("random", "noisy", 0.05, 16)]
            for dgp, base, alpha, seed in cells:
                for integ, corr, tau, cmax, eta, win, H, s, th0 in grid():
                    emit(fh, Cfg(dgp, base, seed, alpha, H, s, integ, corr, tau, cmax, eta, win, th0))
                    n += 1
                print(f"cell {dgp}/{base}/{alpha}/{seed} done, n={n}", flush=True)
        else:
            ns = int(sys.argv[3])
            rng = random.Random(2026)
            g = list(grid())
            for j in range(ns):
                integ, corr, tau, cmax, eta, win, H, s, th0 = rng.choice(g)
                dgp, base, alpha = rng.choice(DGPS), rng.choice(BASES), rng.choice(ALPHAS)
                seed = rng.randrange(10**6)
                n_or = rng.choice([150, 300, 600])
                emit(fh, Cfg(dgp, base, seed, alpha, H, s, integ, corr, tau, cmax, eta, win, th0,
                             n_origins=n_or, kappa=rng.choice([1.0, 2.0, 5.0])))
                n += 1
                if n % 500 == 0:
                    print(f"sample n={n}", flush=True)
    print("DONE", n)


if __name__ == "__main__":
    main()
