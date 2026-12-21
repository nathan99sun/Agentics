"""Benchmark (1) grid: several workflow variants x the same decision months, each run judged and scored out of sample.

For Agostino's question (2026-12-17): does a higher benchmark score go with a higher out-of-sample Sharpe ratio?
Each job = run_month (pipeline) -> judge (process score, blind to outcomes) -> oos.json (next-month return of the final
rule, computed identically for every variant: equal-weighted long-short = (BUY - universe) + (universe - SELL), an
empty side contributing 0; a rule that cannot be parsed holds nothing and earns 0).

    python -m benchmarks.b1_grid --variants v2_4o --months 2024-07,2024-08 --workers 2
    python -m benchmarks.b1_grid --workers 6          # everything, resumable (finished steps are skipped)
"""
from __future__ import annotations

import argparse
import contextlib
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from .common import LOCAL

GRID = LOCAL / "b1" / "grid"
GPT4O, MINI = "openai/gpt-4o-2024-08-06", "openai/gpt-4o-mini-2024-07-18"
VARIANTS = {
    "preprint_4o": dict(arm="preprint", model=GPT4O),
    "revised_4o": dict(arm="revised", model=GPT4O),
    "v2_4o": dict(arm="v2", model=GPT4O),
    "preprint_mini": dict(arm="preprint", model=MINI),
    "revised_mini": dict(arm="revised", model=MINI),
    "v2_mini": dict(arm="v2", model=MINI),
    "v3_4o": dict(arm="v3", model=GPT4O),
    "v3_mini": dict(arm="v3", model=MINI),
    "v4_4o": dict(arm="v4", model=GPT4O, max_rounds=10),
    "v4_mini": dict(arm="v4", model=MINI, max_rounds=10),
    "v5_4o": dict(arm="v5", model=GPT4O, max_rounds=10),
    "v6_4o": dict(arm="v6", model=GPT4O, max_rounds=10),
    "v7_4o": dict(arm="v7", model=GPT4O, max_rounds=10),
    "v8_4o": dict(arm="v8", model=GPT4O, max_rounds=10),
    # ablations of v8 (2026-12-21): a single ACE round; one generator agent instead of the fundamentals + sentiment pair
    "v8_1round_4o": dict(arm="v8", model=GPT4O, min_rounds=1, max_rounds=1),
    "v8_single_4o": dict(arm="v8", model=GPT4O, max_rounds=10, v8_opts={"single_generator": True}),
}
# Display names (2026-12-21): each version is named after the mechanism it adds; the ids above stay as folder names.
NAMES = {"preprint_4o": "ACE-Preprint", "preprint_mini": "ACE-Preprint (mini)", "revised_4o": "ACE-Leakproof",
         "revised_mini": "ACE-Leakproof (mini)", "v2_4o": "ACE-Objective", "v2_mini": "ACE-Objective (mini)",
         # v3-v6 are the steps that built ACE-Rulebook (v7); they only ran the Jul/Aug 2024 pilot.
         "v3_4o": "Rulebook step v3", "v3_mini": "Rulebook step v3 (mini)", "v4_4o": "Rulebook step v4",
         "v4_mini": "Rulebook step v4 (mini)", "v5_4o": "Rulebook step v5", "v6_4o": "Rulebook step v6",
         "v7_4o": "ACE-Rulebook", "v8_4o": "ACE-Parsimony",
         "v8_1round_4o": "ACE-Parsimony, 1 round", "v8_single_4o": "ACE-Parsimony, 1 generator"}
# Decision months whose 12-month training window is fully covered by the news data (2023-04 onwards), through the
# last month with next-month returns. All are after the GPT-4o / 4o-mini training cutoff (Oct 2023).
MONTHS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2024-05-31", "2025-11-30", freq="ME")]


def oos(run: str) -> dict:
    from .b1_judge import B1, cross_section
    from .b1_v2 import apply_rule, extract_unified, long_short
    meta = json.loads((B1 / run / "meta.json").read_text())
    ev = meta["eval_date"]
    txt = next((B1 / run).glob("systematic_strategy_*.txt")).read_text()
    rule = extract_unified(txt)
    X = cross_section(ev).assign(datadate=ev)
    res = {"run": run, "eval_date": ev, "return_month": (pd.Timestamp(ev) + pd.offsets.MonthEnd(1)).strftime("%Y-%m"),
           "BUY": rule["BUY"], "SELL": rule["SELL"], "error": None}
    try:
        if not rule["BUY"] or not rule["SELL"]:
            raise ValueError("no BUY/SELL line in the final unified rule")
        a = apply_rule(X, rule["BUY"], rule["SELL"])
        res.update(long_short(a.ret_fwd_1, a.buy == 1, a.sell == 1))
        res["overlap"] = int(((a.buy == 1) & (a.sell == 1)).sum())
    except Exception as e:                       # unparseable rule: no positions
        res.update(n_buy=0, n_sell=0, buy_edge=0.0, sell_short_edge=0.0, long_short=0.0, universe=X.ret_fwd_1.mean(),
                   error=f"{type(e).__name__}: {e}")
    return res


def job(variant: str, eval_date: str) -> dict:
    from .b1_ace_pipeline import run_month
    from .b1_judge import B1, judge
    v = VARIANTS[variant]
    run = f"grid/{variant}/{eval_date[:7]}"
    d = B1 / run
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(d / "job.log", "a") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            if not (d / "meta.json").exists():
                run_month(eval_date, model=v["model"], arm=v["arm"], run=run,
                          **{k: v[k] for k in ("min_rounds", "max_rounds", "v8_opts") if k in v})
            judged = True
            if not (d / "judge.json").exists():
                try:
                    judge(run)
                except Exception:                 # e.g. judge credit exhausted: keep the run and its OOS, judge later
                    traceback.print_exc()
                    judged = False
            r = oos(run)
            (d / "oos.json").write_text(json.dumps(r, indent=2, default=float))
            return {"run": run, "ok": True, "judged": judged, "secs": round(time.time() - t0)}
        except Exception as e:
            traceback.print_exc()
            return {"run": run, "ok": False, "error": f"{type(e).__name__}: {e}", "secs": round(time.time() - t0)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--months", default="", help="YYYY-MM list; default: all of MONTHS")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    months = [m for m in MONTHS if not a.months or m[:7] in a.months.split(",")]
    jobs = [(v, m) for m in months for v in a.variants.split(",")]
    todo = [j for j in jobs if not all((GRID / j[0] / j[1][:7] / f).exists() for f in ("oos.json", "judge.json"))]
    print(f"{len(jobs)} jobs, {len(todo)} to do, {a.workers} workers", flush=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=ctx, max_tasks_per_child=1) as ex:
        futs = {ex.submit(job, *j): j for j in todo}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
            except Exception as e:
                r = {"run": futs[f], "ok": False, "error": repr(e)}
            print(f"[{k}/{len(todo)}] {json.dumps(r)}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(main())
