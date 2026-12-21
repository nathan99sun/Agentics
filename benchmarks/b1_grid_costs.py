"""Token use and estimated cost of every grid run (pipeline + judge), by variant and month.

Reads b1/grid/<variant>/<YYYY-MM>/meta.json (GPT usage, seconds, rounds) and judge.json (Claude judge usage).
Writes results/b1_grid_costs.csv (one row per run) and prints a per-variant summary.

    python -m benchmarks.b1_grid_costs

Prices (USD per million tokens) are list prices at the time of writing and only give an estimate; check the providers'
pricing pages. The judge's cache writes are priced at 1.25x input (5-minute cache).
"""
from __future__ import annotations

import json

import pandas as pd

from .b1_grid import GRID
from .common import RESULTS

PRICE = {  # input, output per 1M tokens
    "openai/gpt-4o-2024-08-06": (2.50, 10.00),
    "openai/gpt-4o-mini-2024-07-18": (0.15, 0.60),
}
JUDGE = {"input": 4.00, "output": 20.00, "cache_write": 5.00, "cache_read": 0.20}   # claude-opus-5-5


def load() -> pd.DataFrame:
    rows = []
    for meta in sorted(GRID.glob("*/*/meta.json")):
        d = meta.parent
        if d.parent.name.startswith("_"):
            continue
        m = json.loads(meta.read_text())
        u = m.get("usage") or {}
        pi, po = PRICE.get(m.get("model"), (float("nan"), float("nan")))
        r = {"variant": d.parent.name, "month": d.name, "model": m.get("model"), "arm": m.get("arm"),
             "rounds": m.get("rounds", m.get("iterations")), "seconds": m.get("seconds"), "steps": m.get("steps"),
             "gpt_prompt_tokens": u.get("prompt_tokens", 0), "gpt_completion_tokens": u.get("completion_tokens", 0)}
        r["gpt_cost"] = (r["gpt_prompt_tokens"] * pi + r["gpt_completion_tokens"] * po) / 1e6
        jf = d / "judge.json"
        if jf.exists():
            ju = json.loads(jf.read_text()).get("usage") or {}
            r.update(judge_input=ju.get("input_tokens", 0), judge_output=ju.get("output_tokens", 0),
                     judge_cache_write=ju.get("cache_creation_input_tokens", 0),
                     judge_cache_read=ju.get("cache_read_input_tokens", 0))
            r["judge_cost"] = (r["judge_input"] * JUDGE["input"] + r["judge_output"] * JUDGE["output"]
                               + r["judge_cache_write"] * JUDGE["cache_write"]
                               + r["judge_cache_read"] * JUDGE["cache_read"]) / 1e6
        rows.append(r)
    R = pd.DataFrame(rows)
    R["total_cost"] = R.gpt_cost.fillna(0) + R.get("judge_cost", 0).fillna(0)
    return R


def main():
    R = load()
    R.to_csv(RESULTS / "b1_grid_costs.csv", index=False)
    g = R.groupby("variant")
    S = pd.DataFrame({"runs": g.size(), "judged": g.judge_cost.count(),
                      "rounds": g.rounds.mean().round(1), "minutes": (g.seconds.mean() / 60).round(1),
                      "gpt_tokens_k": ((g.gpt_prompt_tokens.mean() + g.gpt_completion_tokens.mean()) / 1e3).round(0),
                      "gpt_$_per_run": g.gpt_cost.mean().round(2), "judge_$_per_run": g.judge_cost.mean().round(2),
                      "total_$": g.total_cost.sum().round(2)})
    pd.set_option("display.width", 200)
    print(S.to_string())
    print(f"\nAll runs: GPT ${R.gpt_cost.sum():.2f} + judge ${R.judge_cost.sum():.2f} = ${R.total_cost.sum():.2f} (estimates)")
    return R, S


if __name__ == "__main__":
    main()
