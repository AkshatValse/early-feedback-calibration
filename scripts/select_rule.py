#!/usr/bin/env python
"""Apply the pre-registered validation criterion to a sim_study summary (ADR-004 bake-off; methods review B2).

Criterion (docs/evaluation_protocol.md, "Validation selection criterion"): within each family, minimise the
mean log quantile score subject to |exceedance - alpha| <= coverage_tol (default 0.01); ties are broken by
excess misses after up events (fewer is better; the ex-post event set named by `bakeoff.event_set`, default
expost_k2, with the unsuffixed `excess_mean` column as fallback). The candidates of a family are the
configurations of the bake-off subset (`bakeoff` section of the study config: families, `restrict`, and
`eta_none` for the 'none' families; evf.sim_runner.bakeoff_specs), so every family has the same budget.

The selection is made per family, per seed, per (DGP, base, K, level) with the ORACLE BASE EXCLUDED (it is
calibrated by construction). Then, per (seed, DGP, base, K, level), the family winners are compared with
the same criterion to name the overall winner, and per (DGP, base, K, level) the script reports whether the
same family wins in every seed. "Winner per family" in the report is the modal winning configuration of
that family over the cells, with its share.

Inputs: results/<run_id>/summary.csv (+ meta.json for the bake-off rule, or --config).
Outputs (in the run directory unless --out): selection.csv (per-family winners), selection_overall.csv
(winning family per cell and seed), selection_consistency.csv (holds-in-every-seed per cell), selection.md
(the tables printed to stdout).

Usage:
    .venv/bin/python scripts/select_rule.py --run results/<run_id> [--config configs/sim_study.yaml] [--tol 0.01]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import evf.sim_runner as R

CELL_KEYS = ["family", "base", "K", "level"]           # (DGP, base, K, level)
CONFIG_COLS = ["integrator", "correction", "use_early", "eta", "window_offset", "kappa", "tau", "deadband", "cmax"]
SCORE_COL = "quantile_score_log"
DEFAULT_TOL = 0.01
SCORE_TIE_TOL = 1e-9                                   # scores within this are a tie (float noise)


# ------------------------------------------------------------------------------------ inputs
def load_bakeoff(run_dir: Path | None, config_path: Path | None) -> dict:
    """The bake-off rule: from --config when given, else from <run>/meta.json (config recorded at run time),
    else evf.sim_runner.DEFAULT_BAKEOFF."""
    if config_path is not None:
        cfg = R.load_study_config(config_path)
        return dict(cfg.get("bakeoff") or R.DEFAULT_BAKEOFF)
    if run_dir is not None and (run_dir / "meta.json").exists():
        meta = json.loads((run_dir / "meta.json").read_text())
        bo = (meta.get("config") or {}).get("bakeoff")
        if bo:
            return dict(bo)
    return dict(R.DEFAULT_BAKEOFF)


def excess_column(summary: pd.DataFrame, bakeoff: dict) -> str:
    """The tie-break column: excess_mean_<event_set> when present, else excess_mean."""
    tag = str(bakeoff.get("event_set", "")) if bakeoff else ""
    col = f"excess_mean_{tag}" if tag else "excess_mean"
    return col if col in summary.columns else "excess_mean"


def bakeoff_rows(summary: pd.DataFrame, bakeoff: dict, exclude_oracle: bool = True) -> pd.DataFrame:
    """Rows of a summary that belong to the bake-off subset: arm in `families`, `restrict` satisfied, 'none'
    arms at the `eta_none` etas; the oracle base dropped unless exclude_oracle is False."""
    fams = set(bakeoff.get("families") or R.DEFAULT_BAKEOFF["families"])
    restrict = bakeoff.get("restrict") or {}
    eta_none = {float(e) for e in bakeoff["eta_none"]} if bakeoff.get("eta_none") else None
    keep = np.zeros(len(summary), dtype=bool)
    for i, (_, row) in enumerate(summary.iterrows()):
        if row["arm"] not in fams:
            continue
        s = R.spec_from_row(row)
        if not R.in_subset(s, restrict):
            continue
        if not s.has_window and eta_none is not None and not any(np.isclose(s.eta, e) for e in eta_none):
            continue
        keep[i] = True
    out = summary[keep]
    if exclude_oracle:
        out = out[out["base"] != "oracle"]
    return out.reset_index(drop=True)


def _label(row: pd.Series) -> str:
    return R.spec_from_row(row).label


def _alpha(row: pd.Series) -> float:
    return float(row["alpha"]) if "alpha" in row and np.isfinite(row["alpha"]) else 1.0 - float(row["level"])


# --------------------------------------------------------------------------------- selection
def _pick(g: pd.DataFrame, tol: float, excess_col: str) -> tuple[pd.Series | None, bool]:
    """The winner of a candidate set under the criterion: feasible = |exc - alpha| <= tol and a finite score;
    min score; ties (within SCORE_TIE_TOL) by the excess column (ascending); then a deterministic order.
    Returns (row or None, tie_broken)."""
    dev = (g["exceedance"] - g.apply(_alpha, axis=1)).abs()
    feas = g[(dev <= tol + 1e-12) & np.isfinite(g[SCORE_COL].to_numpy(dtype=float))]
    if feas.empty:
        return None, False
    best = float(feas[SCORE_COL].min())
    tied = feas[feas[SCORE_COL] <= best + SCORE_TIE_TOL]
    tie_broken = len(tied) > 1
    order = [excess_col] + [c for c in ("eta", "window_offset", "kappa", "tau", "deadband") if c in tied.columns]
    tied = tied.sort_values(order, kind="stable", na_position="last")
    return tied.iloc[0], tie_broken


def select_within_family(df: pd.DataFrame, tol: float = DEFAULT_TOL, excess_col: str = "excess_mean") -> pd.DataFrame:
    """Per (family=arm, seed, DGP, base, K, level): the winning configuration. Rows with no feasible candidate
    carry feasible=False, the closest-coverage candidate as `fallback_label` and NaN winner columns."""
    rows = []
    for (arm, seed, dgp, base, K, level), g in df.groupby(["arm", "seed"] + CELL_KEYS, sort=True):
        alpha = _alpha(g.iloc[0])
        win, tie = _pick(g, tol, excess_col)
        dev = (g["exceedance"] - alpha).abs()
        n_feas = int(((dev <= tol + 1e-12) & np.isfinite(g[SCORE_COL].to_numpy(dtype=float))).sum())
        row = {"arm": arm, "seed": int(seed), "family": dgp, "base": base, "K": int(K), "level": float(level),
               "alpha": alpha, "n_candidates": len(g), "n_feasible": n_feas, "feasible": win is not None,
               "tie_broken": bool(tie)}
        if win is not None:
            row.update({c: win[c] for c in CONFIG_COLS if c in win})
            row.update({"label": _label(win), "score": float(win[SCORE_COL]), "exceedance": float(win["exceedance"]),
                        "abs_dev": float(abs(win["exceedance"] - alpha)),
                        "excess": float(win[excess_col]) if excess_col in win and np.isfinite(win[excess_col]) else np.nan,
                        "mean_log_width": float(win["mean_log_width"]) if "mean_log_width" in win else np.nan})
        else:
            closest = g.loc[dev.idxmin()]
            row.update({c: np.nan for c in CONFIG_COLS})
            row.update({"label": "", "score": np.nan, "exceedance": np.nan, "abs_dev": np.nan, "excess": np.nan,
                        "mean_log_width": np.nan, "fallback_label": _label(closest),
                        "fallback_abs_dev": float(abs(closest["exceedance"] - alpha))})
        rows.append(row)
    out = pd.DataFrame(rows)
    if "fallback_label" not in out.columns:
        out["fallback_label"], out["fallback_abs_dev"] = "", np.nan
    return out


def select_overall(winners: pd.DataFrame) -> pd.DataFrame:
    """Per (seed, DGP, base, K, level): the winning family among the feasible family winners (min score, ties
    by excess, then arm name)."""
    rows = []
    for (seed, dgp, base, K, level), g in winners.groupby(["seed"] + CELL_KEYS, sort=True):
        f = g[g["feasible"]]
        row = {"seed": int(seed), "family": dgp, "base": base, "K": int(K), "level": float(level),
               "n_families": len(g), "n_families_feasible": len(f)}
        if f.empty:
            row.update({"winner_arm": "", "winner_label": "", "score": np.nan, "excess": np.nan, "runner_up_arm": "",
                        "score_margin": np.nan, "n_tied": 0, "decided_by_name": False})
        else:
            best = float(f["score"].min())
            tied = f[f["score"] <= best + SCORE_TIE_TOL].sort_values(["excess", "arm"], kind="stable", na_position="last")
            w = tied.iloc[0]
            rest = f[f["arm"] != w["arm"]]
            # families with identical bounds (e.g. every window rule at K = 0, where nothing is pending) tie on the
            # score AND the excess; the arm name then decides, which is arbitrary and is flagged, not hidden
            by_name = len(tied) > 1 and bool(np.isclose(float(tied.iloc[1]["excess"]), float(w["excess"]), atol=SCORE_TIE_TOL,
                                                       rtol=0.0, equal_nan=True))
            row.update({"n_tied": len(tied), "decided_by_name": by_name,
                        "winner_arm": w["arm"], "winner_label": w["label"], "score": float(w["score"]), "excess": float(w["excess"]),
                        "runner_up_arm": str(rest.sort_values("score").iloc[0]["arm"]) if len(rest) else "",
                        "score_margin": float(rest["score"].min() - w["score"]) if len(rest) else np.nan})
        rows.append(row)
    return pd.DataFrame(rows)


def consistency(overall: pd.DataFrame) -> pd.DataFrame:
    """Per (DGP, base, K, level): the winning family per seed and whether it is the same in every seed."""
    rows = []
    for (dgp, base, K, level), g in overall.groupby(CELL_KEYS, sort=True):
        g = g.sort_values("seed")
        wins = [w for w in g["winner_arm"] if w]
        modal = pd.Series(wins).mode().iloc[0] if wins else ""
        rows.append({"family": dgp, "base": base, "K": int(K), "level": float(level), "n_seeds": len(g),
                     "n_seeds_with_winner": len(wins), "winner_by_seed": ", ".join(f"{s}:{w or '-'}" for s, w in zip(g["seed"], g["winner_arm"])),
                     "modal_winner": modal, "n_decided_by_name": int(g["decided_by_name"].sum()),
                     "holds_in_every_seed": bool(wins) and len(set(wins)) == 1 and len(wins) == len(g)})
    return pd.DataFrame(rows)


def family_report(winners: pd.DataFrame) -> pd.DataFrame:
    """Per (K, level, family): the modal winning configuration, its share over the cells x seeds where the
    family had a feasible candidate, and the mean score / |exc - alpha| / excess of the winners."""
    rows = []
    for (K, level, arm), g in winners.groupby(["K", "level", "arm"], sort=True):
        f = g[g["feasible"]]
        labels = f["label"]
        modal = labels.mode().iloc[0] if len(labels) else ""
        rows.append({"K": int(K), "level": float(level), "arm": arm, "n_cells": len(g), "n_feasible": len(f),
                     "modal_config": modal, "modal_share": float((labels == modal).mean()) if len(labels) else np.nan,
                     "mean_score": float(f["score"].mean()) if len(f) else np.nan,
                     "mean_abs_dev": float(f["abs_dev"].mean()) if len(f) else np.nan,
                     "mean_excess": float(f["excess"].mean()) if len(f) else np.nan,
                     "mean_log_width": float(f["mean_log_width"].mean()) if len(f) else np.nan})
    return pd.DataFrame(rows)


def overall_report(overall: pd.DataFrame, cons: pd.DataFrame) -> pd.DataFrame:
    """Per (K, level): the modal winning family over cells x seeds, its share, and the fraction of cells where
    the winner holds in every seed."""
    rows = []
    for (K, level), g in overall.groupby(["K", "level"], sort=True):
        wins = g[g["winner_arm"] != ""]["winner_arm"]
        modal = wins.mode().iloc[0] if len(wins) else ""
        c = cons[(cons["K"] == K) & (cons["level"] == level)]
        rows.append({"K": int(K), "level": float(level), "n_cells_x_seeds": len(g), "n_with_winner": len(wins),
                     "modal_winner": modal, "modal_share": float((wins == modal).mean()) if len(wins) else np.nan,
                     "frac_cells_holding_in_every_seed": float(c["holds_in_every_seed"].mean()) if len(c) else np.nan,
                     "frac_decided_by_name": float(g["decided_by_name"].mean()),
                     "mean_score_margin": float(g["score_margin"].mean()) if g["score_margin"].notna().any() else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------- reporting
def _md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    if df.empty:
        return "(no rows)"
    cols = list(df.columns)

    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else floatfmt.format(v)
        if isinstance(v, (bool, np.bool_)):
            return "yes" if v else "no"
        return str(v)

    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def markdown_report(winners: pd.DataFrame, overall: pd.DataFrame, cons: pd.DataFrame, bakeoff: dict, tol: float,
                    excess_col: str, run_name: str) -> str:
    fam = family_report(winners)
    ov = overall_report(overall, cons)
    n_seeds = int(winners["seed"].nunique()) if len(winners) else 0
    n_cells = winners.groupby(CELL_KEYS).ngroups if len(winners) else 0
    lines = [f"# Bake-off selection: {run_name}", "",
             (f"Criterion: min mean log quantile score s.t. |exceedance - alpha| <= {tol:g}; ties by `{excess_col}` "
              f"(fewer excess misses after up events). Oracle base excluded. Budget {bakeoff.get('budget', '?')} "
              f"configurations per family; families: {', '.join(bakeoff.get('families', []))}. "
              f"Seeds: {n_seeds}; cells (DGP x base x K x level): {n_cells}."),
             "", "## Winner per family (modal winning configuration per K x level)", "", _md_table(fam), "",
             "## Overall winner per K x level (family winning the most cells x seeds)", "", _md_table(ov), "",
             "## Does the overall winner hold in every seed? (per DGP x base x K x level)", "",
             _md_table(cons[["family", "base", "K", "level", "modal_winner", "winner_by_seed", "n_decided_by_name",
                             "holds_in_every_seed"]]),
             "", ("`n_decided_by_name` / `frac_decided_by_name`: cells where the winning family tied with another on the "
                  "score AND the excess (identical bounds, e.g. every window rule at K = 0), so the arm name chose; "
                  "such a winner is not evidence for that family."), ""]
    infeasible = winners[~winners["feasible"]]
    if len(infeasible):
        lines += [f"## Family x cell x seed combinations with NO configuration within the coverage tolerance: {len(infeasible)}", "",
                  _md_table(infeasible[["arm", "seed", "family", "base", "K", "level", "n_candidates", "fallback_label", "fallback_abs_dev"]]), ""]
    return "\n".join(lines)


def run_selection(summary: pd.DataFrame, bakeoff: dict, tol: float) -> dict:
    """Everything the script writes, as DataFrames / strings, from a summary table and a bake-off rule."""
    excess_col = excess_column(summary, bakeoff)
    cand = bakeoff_rows(summary, bakeoff, exclude_oracle=True)
    winners = select_within_family(cand, tol, excess_col)
    overall = select_overall(winners) if len(winners) else pd.DataFrame(columns=["seed"] + CELL_KEYS + ["winner_arm"])
    cons = consistency(overall) if len(overall) else pd.DataFrame(columns=CELL_KEYS + ["holds_in_every_seed"])
    return {"candidates": cand, "winners": winners, "overall": overall, "consistency": cons, "excess_col": excess_col}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="results/<run_id> of scripts/sim_study.py")
    ap.add_argument("--config", type=Path, default=None, help="study config for the bake-off rule (default: meta.json)")
    ap.add_argument("--tol", type=float, default=None, help="coverage tolerance (default: bakeoff.coverage_tol or 0.01)")
    ap.add_argument("--out", type=Path, default=None, help="output directory (default: the run directory)")
    args = ap.parse_args(argv)
    run_dir = args.run
    summary = pd.read_csv(run_dir / "summary.csv")
    bakeoff = load_bakeoff(run_dir, args.config)
    tol = float(args.tol if args.tol is not None else bakeoff.get("coverage_tol", DEFAULT_TOL))
    res = run_selection(summary, bakeoff, tol)
    out = args.out or run_dir
    out.mkdir(parents=True, exist_ok=True)
    res["winners"].to_csv(out / "selection.csv", index=False)
    res["overall"].to_csv(out / "selection_overall.csv", index=False)
    res["consistency"].to_csv(out / "selection_consistency.csv", index=False)
    md = markdown_report(res["winners"], res["overall"], res["consistency"], bakeoff, tol, res["excess_col"], run_dir.name)
    (out / "selection.md").write_text(md + "\n")
    cand = res["candidates"]
    sizes = cand.groupby(["arm", "seed"] + CELL_KEYS).size().groupby("arm").max() if len(cand) else pd.Series(dtype=int)
    print(md)
    print(f"\ncandidates per family (max over cells): {sizes.to_dict()}")
    print(f"wrote {out / 'selection.csv'}, selection_overall.csv, selection_consistency.csv, selection.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
