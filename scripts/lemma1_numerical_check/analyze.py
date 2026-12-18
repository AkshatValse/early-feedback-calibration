import json
import sys
from collections import Counter

import numpy as np

rows = []
for fn in sys.argv[1:]:
    with open(fn) as fh:
        rows += [json.loads(l) for l in fh]
print(f"total runs: {len(rows)}")
sk = [r for r in rows if r["skipped"]]
ok = [r for r in rows if not r["skipped"]]
print(f"skipped (A3 fails post hoc): {len(sk)}; evaluated: {len(ok)}")
print("skipped theta0 breakdown:", Counter(r["cfg"]["theta0"] for r in sk))

# A5 and telescoping
bad_pend = [r for r in ok if r["max_pending"] > r["K"] + 1]
print(f"(A5) max_pending > K+1: {len(bad_pend)}")
print("max_pending == K+1 attained in", sum(r["max_pending"] == r["K"] + 1 for r in ok), "runs")
print("telescoping failures:", sum(not r["telescoping_ok"] for r in ok))
print("err/score mismatches:", sum("mismatch" in r["reason"] for r in ok))

# violations
vi = [r for r in ok if r["viol_i"]]
vis = [r for r in ok if r["viol_i_strict"]]
vii = [r for r in ok if r["viol_ii"]]
print(f"(i) violations C=cmax: {len(vi)};  (i) violations C=max|c|: {len(vis)};  (ii) violations: {len(vii)}")
for r in (vi + vis + vii)[:10]:
    print("  VIOLATION:", r["cfg"], {k: r[k] for k in ("B", "C_act", "K", "ratio_i", "ratio_ii")})

# tightness
ri = np.array([r["ratio_i"] for r in ok])
ris = np.array([r["ratio_i_strict"] for r in ok if r["ratio_i_strict"] == r["ratio_i_strict"]])
ov = np.array([r["overshoot_frac_i"] for r in ok])
rii = np.array([r["ratio_ii"] for r in ok])
riis = np.array([r["ratio_ii_strict"] for r in ok if r["ratio_ii_strict"] == r["ratio_ii_strict"]])
print()
print(f"(i)  ratio theta/bound  C=cmax : max {ri.max():.4f}  p99 {np.percentile(ri, 99):.4f}  median {np.median(ri):.4f}")
print(f"(i)  ratio theta/bound  C=max|c|: max {ris.max():.4f}  p99 {np.percentile(ris, 99):.4f}")
print(f"(i)  overshoot beyond +-(B+C) as frac of (K+1)*eta*{{alpha,1-alpha}}: max {ov.max():.4f}; "
      f"#runs with theta outside [-(B+C),(B+C)]: {(ov > 1e-12).sum()}")
print(f"(ii) ratio dev/bound    C=cmax : max {rii.max():.4f}  p99 {np.percentile(rii, 99):.4f}  median {np.median(rii):.4f}")
print(f"(ii) ratio dev/bound    C=max|c|: max {riis.max():.4f}  p99 {np.percentile(riis, 99):.4f}")

def show(r, keys):
    c = r["cfg"]
    return (f"dgp={c['dgp']} base={c['base']} seed={c['seed']} a={c['alpha']} H={c['horizon']} s={c['stride']} "
            f"int={c['integrator']} corr={c['correction']} tau={c['tau']} cmax={c['cmax']} eta={c['eta']} "
            f"W={c['window']} th0={c['theta0']} | " + " ".join(f"{k}={r[k]:.4g}" if isinstance(r[k], float) else f"{k}={r[k]}" for k in keys))

print("\nTop 5 runs by (i) ratio (C=cmax):")
for r in sorted(ok, key=lambda r: -r["ratio_i"])[:5]:
    print(" ", show(r, ["B", "C_act", "K", "theta_min", "theta_max", "ratio_i", "overshoot_frac_i"]))
print("\nTop 5 runs by overshoot fraction:")
for r in sorted(ok, key=lambda r: -r["overshoot_frac_i"])[:5]:
    print(" ", show(r, ["B", "C_act", "K", "theta_min", "theta_max", "overshoot_frac_i"]))
print("\nTop 5 runs by (ii) ratio (C=cmax):")
for r in sorted(ok, key=lambda r: -r["ratio_ii"])[:5]:
    print(" ", show(r, ["B", "K", "T", "n_miss", "worst_ii_T", "worst_ii_dev", "worst_ii_bound", "ratio_ii"]))

# coverage of factors among evaluated runs
print("\nFactor coverage among evaluated runs:")
for key in ("integrator", "correction", "tau", "cmax", "eta", "window", "horizon", "theta0", "alpha", "dgp", "base"):
    print(f"  {key}: {dict(Counter(r['cfg'][key] for r in ok))}")
print("  K:", dict(Counter(r["K"] for r in ok)))
print("  distinct seeds:", len(set(r["cfg"]["seed"] for r in ok)))
