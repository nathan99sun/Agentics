"""Corrected-data results for benchmark (1), exported for the summary notebook (portfolio-level only, no licensed data).

    python -m benchmarks.b1_corrected      # results/b1_corrected_runs.csv and results/b1_published_check.csv
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .b1_data import firms, leak_check
from .b1_evaluation import MONTHS, baselines
from .b1_grid import GRID, NAMES
from .common import RESULTS

SHOW = ("preprint_clean", "r1_clean", "v8_clean", "preprint_4o", "v7_4o", "v8_4o", "v8_1round_4o", "v8_single_4o")

# TradingAgents (arXiv 2412.20138v4, Table 1; 1 Jan - 29 Mar 2024, 61 trading days): annualized Sharpe ratios as published
PUBLISHED = [("AAPL", 8.21, -1.29), ("GOOGL", 6.39, 1.35), ("AMZN", 5.60, 3.53)]


def runs() -> pd.DataFrame:
    from .b1_judge import cross_section
    from .b1_v2 import apply_rule, long_short
    rows = []
    for v in SHOW:
        for ev in MONTHS:
            f = GRID / v / ev[:7] / "oos.json"
            if not f.exists():
                continue
            o = json.loads(f.read_text())
            r = {"variant": v, "name": NAMES[v], "month": ev[:7], "BUY": o["BUY"], "SELL": o["SELL"], "reported": o["long_short"]}
            try:
                X = cross_section(ev).assign(datadate=ev)          # corrected data, whatever the agents saw
                a = apply_rule(X, o["BUY"], o["SELL"])
                r.update(long_short(a.ret_fwd_1, a.buy == 1, a.sell == 1))
            except Exception as e:                                 # a rule that cannot be executed holds nothing
                r.update(n_buy=0, n_sell=0, long_short=0.0, error=type(e).__name__)
            rows.append(r)
    return pd.DataFrame(rows)


def baseline_returns() -> pd.DataFrame:
    """Monthly long-short return of the no-agent portfolios, same months and universe."""
    from .b1_evaluation import X
    out = {}
    for k, pos in baselines().items():
        out[k] = {ev[:7]: X(ev).ret_fwd_1.values[pos[ev][0]].mean() - X(ev).ret_fwd_1.values[pos[ev][1]].mean() for ev in MONTHS}
    return pd.DataFrame(out).rename_axis("month")


def process_facts() -> pd.DataFrame:
    """What the code can count in each run: rules tested, thresholds copied from the prompt, look-ahead, usable portfolios."""
    from .b1_judge import audit, load_trajectory
    rows = []
    for v in ("preprint_clean", "r1_clean", "v8_clean"):
        for ev in MONTHS:
            a = audit(*load_trajectory(f"grid/{v}/{ev[:7]}"))
            o, n = json.loads((GRID / v / ev[:7] / "oos.json").read_text()), a["tool_calls_by_tool"]
            rows.append({"name": NAMES[v], "month": ev[:7], "copied": a["share_of_final_conditions_copied"],
                         "tests": len(a["training_queries_using_ret_fwd_1"]) + sum(n.get(k, 0) for k in ("evaluate_rulebook", "try_deltas", "explore_variable")),
                         "look_ahead": len(a["possible_look_ahead"]) > 0, "n_buy": o["n_buy"], "n_sell": o["n_sell"],
                         "executable": not o["error"], "tokens": sum(a["tokens"].values())})
    return pd.DataFrame(rows)


def published() -> pd.DataFrame:
    """Sampling error of a Sharpe ratio measured over 61 trading days (Lo 2002, iid): how much a published number can carry."""
    rows = []
    for tk, sr, bh in PUBLISHED:
        se = lambda s: np.sqrt(252 / 61 * (1 + s * s / 252 / 2))
        rows.append({"stock": tk, "agent Sharpe": sr, "buy-and-hold Sharpe": bh, "SE": se(sr), "95% low": sr - 1.96 * se(sr),
                     "95% high": sr + 1.96 * se(sr)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    R = runs()
    R.to_csv(RESULTS / "b1_corrected_runs.csv", index=False)
    baseline_returns().to_csv(RESULTS / "b1_corrected_baselines.csv")
    process_facts().to_csv(RESULTS / "b1_process_facts.csv", index=False)
    published().to_csv(RESULTS / "b1_published_check.csv", index=False)
    pd.concat([leak_check(firms(a)).assign(arm=a) for a in ("clean", "sizeleak", "momleak")]).to_csv(RESULTS / "b1_leak_code_check.csv", index=False)
    print(R.groupby("variant", sort=False)[["reported", "long_short", "n_buy", "n_sell"]].agg("mean").assign(n=R.groupby("variant").size()).round(4))
    print(baseline_returns().mean().round(4)); print(published().round(2))
