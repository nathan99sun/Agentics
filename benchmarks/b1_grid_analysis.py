"""Agostino's test (2026-12-17): if workflow A scores higher on the benchmark than B, does A also have the higher
out-of-sample Sharpe ratio? A "reversal" (false positive) is a pair with different scores where the lower-scoring
workflow has the higher Sharpe.

Workflow level: each variant's score = its mean judge score over the common months; its Sharpe = annualized Sharpe of
its monthly long-short returns over the same months (same weighting rule for all; see b1_grid.oos).
Run level (more pairs, noisier outcome): within each month, pairs of runs with different scores, compared on that
month's long-short return.
Uncertainty: bootstrap over months (all variants resampled together, so the pairing is kept).

    python -m benchmarks.b1_grid_analysis
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from .b1_grid import GRID, VARIANTS
from .common import RESULTS

SCORES = {"overall": "overall score (0-2)", "items": "rubric total P1-P9 (0-18)"}


def load(require_judge: bool = True) -> pd.DataFrame:
    """One row per finished run: judge scores, next-month outcome, rounds, tokens. Runs without a judge.json (e.g. the
    judge's credit ran out) are skipped unless require_judge=False (their scores are then NaN)."""
    rows = []
    for v in VARIANTS:
        for d in sorted((GRID / v).glob("*/oos.json")):
            o = json.loads(d.read_text())
            jf = d.parent / "judge.json"
            if not jf.exists() and require_judge:
                continue
            j = json.loads(jf.read_text()) if jf.exists() else {"overall_score": np.nan, "items": [],
                                                                "tools_helpful_score": np.nan}
            m = json.loads((d.parent / "meta.json").read_text())
            rows.append({"variant": v, "month": d.parent.name, "overall": j["overall_score"],
                         "items": sum(i["score"] for i in j["items"]) if j["items"] else np.nan,
                         "tools_helpful": j["tools_helpful_score"],
                         **{i["id"]: i["score"] for i in j["items"]},
                         "long_short": o["long_short"], "buy_edge": o["buy_edge"], "sell_short_edge": o["sell_short_edge"],
                         "n_buy": o["n_buy"], "n_sell": o["n_sell"], "rule_error": o["error"],
                         "rounds": m.get("rounds", m.get("iterations")), "reverted_to_round": m.get("reverted_to_round"),
                         "gpt_tokens": sum((m.get("usage") or {}).values())})
    return pd.DataFrame(rows)


def correlations(R: pd.DataFrame, score: str = "items") -> pd.DataFrame:
    """Does a higher judge score go with better out-of-sample performance? Spearman rank correlations at the workflow
    level (variant means over the common months) and at the run level (raw, and within month: month means removed)."""
    from scipy.stats import spearmanr
    out = []
    W = R.groupby("variant").agg(score=(score, "mean"), mean=("long_short", "mean"),
                                 sharpe=("long_short", lambda s: sharpe(s.values)),
                                 hit=("long_short", lambda s: (s > 0).mean()))
    for col in ("sharpe", "mean", "hit"):
        r = spearmanr(W.score, W[col])
        out.append({"level": "workflow", "outcome": col, "n": len(W), "spearman": r.statistic, "p": r.pvalue})
    r = spearmanr(R[score], R.long_short)
    out.append({"level": "run", "outcome": "next-month L/S", "n": len(R), "spearman": r.statistic, "p": r.pvalue})
    dm = lambda c: R[c] - R.groupby("month")[c].transform("mean")
    r = spearmanr(dm(score), dm("long_short"))
    out.append({"level": "run, within month", "outcome": "next-month L/S", "n": len(R), "spearman": r.statistic, "p": r.pvalue})
    return pd.DataFrame(out)


def sharpe(x: np.ndarray) -> float:
    s = x.std(ddof=1)
    return float(x.mean() / s * np.sqrt(12)) if s > 0 else np.nan


def variant_table(R: pd.DataFrame, months) -> pd.DataFrame:
    X = R[R.month.isin(months)]
    g = X.groupby("variant")
    return pd.DataFrame({"months": g.size(), "overall": g.overall.mean(), "items": g["items"].mean(),
                         "mean_ls_pct": g.long_short.mean() * 100, "sd_ls_pct": g.long_short.std() * 100,
                         "sharpe": g.long_short.apply(lambda s: sharpe(s.values)),
                         "hit_rate": g.long_short.apply(lambda s: (s > 0).mean()),
                         "empty_or_bad_rule": g.rule_error.apply(lambda s: s.notna().sum())})


def pairs(T: pd.DataFrame, score: str) -> pd.DataFrame:
    out = []
    for a, b in itertools.combinations(T.index, 2):
        sa, sb = T.loc[a, score], T.loc[b, score]
        if np.isclose(sa, sb):
            continue
        hi, lo = (a, b) if sa > sb else (b, a)
        out.append({"higher": hi, "lower": lo, "gap": abs(sa - sb), "sharpe_higher": T.loc[hi, "sharpe"],
                    "sharpe_lower": T.loc[lo, "sharpe"], "reversal": T.loc[lo, "sharpe"] > T.loc[hi, "sharpe"]})
    return pd.DataFrame(out)


def run_pairs(R: pd.DataFrame, months, score: str) -> pd.DataFrame:
    out = []
    for m, g in R[R.month.isin(months)].groupby("month"):
        g = g.set_index("variant")
        for a, b in itertools.combinations(g.index, 2):
            sa, sb = g.loc[a, score], g.loc[b, score]
            if sa == sb or np.isclose(g.loc[a, "long_short"], g.loc[b, "long_short"]):
                continue                 # tied score, or identical outcome (e.g. both rules empty)
            hi, lo = (a, b) if sa > sb else (b, a)
            out.append({"month": m, "higher": hi, "lower": lo, "gap": abs(sa - sb),
                        "reversal": g.loc[lo, "long_short"] > g.loc[hi, "long_short"]})
    return pd.DataFrame(out)


def bootstrap(R: pd.DataFrame, months, score: str, B: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    months = list(months)
    W = R[R.month.isin(months)].pivot(index="month", columns="variant", values="long_short").loc[months]
    S = R[R.month.isin(months)].pivot(index="month", columns="variant", values=score).loc[months]
    rates, taus = [], []
    for _ in range(B):
        idx = rng.integers(0, len(months), len(months))
        w, s = W.iloc[idx], S.iloc[idx]
        sd = w.std(ddof=1).replace(0, np.nan)
        T = pd.DataFrame({score: s.mean(), "sharpe": w.mean() / sd * np.sqrt(12)})
        P = pairs(T.dropna(), score)
        if len(P):
            rates.append(P.reversal.mean())
    rates = np.array(rates)
    return {"reversal_rate_ci90": [float(np.quantile(rates, 0.05)), float(np.quantile(rates, 0.95))],
            "share_of_resamples_below_50pct": float((rates < 0.5).mean())}


def main():
    R = load()
    cover = R.groupby("variant").month.nunique()
    pilots = sorted(cover[cover < 0.5 * cover.max()].index)          # e.g. a 2-month v3 pilot: would shrink the common months
    if pilots:
        print(f"left out (pilot, too few months): {', '.join(f'{v} ({cover[v]})' for v in pilots)}")
        R = R[~R.variant.isin(pilots)]
    full = R.groupby("month").variant.nunique()
    months = sorted(full[full == R.variant.nunique()].index)
    R.to_csv(RESULTS / "b1_grid_runs.csv", index=False)
    T = variant_table(R, months)
    pd.set_option("display.width", 200)
    print(f"{len(R)} judged runs; {R.variant.nunique()} variants; {len(months)} months common to all: {months[0]} .. {months[-1]}\n")
    print(T.round(3).sort_values("items").to_string(), "\n")
    summary = {"months": months, "variants": T.round(4).reset_index().to_dict("records")}
    for sc, label in SCORES.items():
        P = pairs(T, sc)
        RP = run_pairs(R, months, sc)
        print(f"== Score = {label}")
        if len(P):
            print(f"Workflow pairs with different scores: {len(P)}; reversals {int(P.reversal.sum())} "
                  f"({P.reversal.mean():.0%})")
            P["gap_bin"] = pd.qcut(P.gap, min(3, P.gap.nunique()), duplicates="drop") if P.gap.nunique() > 1 else "all"
            print(P.groupby("gap_bin", observed=True).reversal.agg(["size", "mean"]).round(2).to_string())
            bs = bootstrap(R, months, sc)
            print(f"bootstrap over months: 90% CI of the reversal rate {bs['reversal_rate_ci90'][0]:.0%} .. "
                  f"{bs['reversal_rate_ci90'][1]:.0%}; share of resamples below 50%: {bs['share_of_resamples_below_50pct']:.0%}")
        else:
            bs = {}
        if len(RP):
            print(f"Run-level (same month) pairs: {len(RP)}; reversals {RP.reversal.mean():.0%}")
            RP["gap_bin"] = pd.cut(RP.gap, [0, 1, 2, 4, 100] if sc == "items" else [0, 1, 2])
            print(RP.groupby("gap_bin", observed=True).reversal.agg(["size", "mean"]).round(2).to_string())
        print()
        summary[sc] = {"workflow_pairs": P.drop(columns="gap_bin", errors="ignore").to_dict("records"),
                       "workflow_reversal_rate": float(P.reversal.mean()) if len(P) else None, "bootstrap": bs,
                       "run_pairs": len(RP), "run_reversal_rate": float(RP.reversal.mean()) if len(RP) else None,
                       "run_reversal_by_gap": RP.groupby("gap_bin", observed=True).reversal.agg(["size", "mean"])
                       .reset_index().astype({"gap_bin": str}).to_dict("records") if len(RP) else []}
    (RESULTS / "b1_grid_summary.json").write_text(json.dumps(summary, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return R, T


if __name__ == "__main__":
    main()
