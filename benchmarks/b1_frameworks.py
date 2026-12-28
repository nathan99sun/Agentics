"""Benchmark (1): the five frameworks and two ablations side by side, for the walkthrough notebook
(`benchmark1_frameworks.ipynb`).

For every framework and decision month it collects what the agents produced and how it was scored:
- the final rulebook: the BUY / SELL rule that is traded, the JSON rulebook and its economic rationale (ACE-Rulebook
  onwards), and the round-by-round objective path (ACE-Objective onwards);
- the judge's scorecard: P1-P9 with justifications, the overall score and summary;
- the out-of-sample result: names per side and the next-month long-short return.

`export()` writes all of that to `results/b1_frameworks.json`, which holds no licensed data (rules are thresholds on
z-scores; outcomes are portfolio-level averages), so the notebook runs from the committed file alone.
`portfolio()` rebuilds the actual names on each side; it needs the licensed databases (see README, "Data").

    python -m benchmarks.b1_frameworks        # rebuild results/b1_frameworks.json from data_local/
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from .b1_grid import GRID, MONTHS
from .common import RESULTS

EXPORT = RESULTS / "b1_frameworks.json"

# The frameworks in the order they were built. Each keeps everything before it and adds one mechanism.
FRAMEWORKS = {
    "preprint_4o": dict(
        name="ACE-Preprint", code="preprint", adds="The published four-agent ACE pipeline",
        agents="Fundamentals gen. + Sentiment gen. -> Reflector -> Curator; Evaluator at the end",
        tools="Raw SQL, firm and news counters", rounds="Exactly 3", rule_format="Free text",
        objective="None (tools only count firms)", checks="None"),
    "revised_4o": dict(
        name="ACE-Leakproof", code="revised",
        adds="Placeholder thresholds in prompts, date-gated tools, a backtest tool",
        agents="Same five agents", tools="Date-gated SQL, forward-return backtest (at least 3 tests a round)",
        rounds="Exactly 3", rule_format="Free text", objective="None",
        checks="No data after the decision date; no example thresholds to copy"),
    "v2_4o": dict(
        name="ACE-Objective", code="v2",
        adds="One objective (mean monthly long-short), training-window lock, CONTINUE/STOP rounds",
        agents="Same five agents", tools="Backtest scored on the objective; data locked to the 12-month window",
        rounds="3-10, Curator says CONTINUE/STOP", rule_format="Free text with BUY/SELL lines",
        objective="Mean monthly long-short over the 12-month training window", checks="Window lock, minimum tests"),
    "v7_4o": dict(
        name="ACE-Rulebook", code="v7 (built in steps v3-v6)",
        adds="JSON rulebook compiled by code; exploration, operator and delta-test tools; code checks; best operator",
        agents="Same five agents", tools="explore_variable, evaluate_rulebook (operator and interaction tables), "
                                         "try_deltas, sentiment_split",
        rounds="3-10; code stops after 2 rounds without gain and keeps the best valid round",
        rule_format="JSON rulebook: percentile conditions + one integration operator per side",
        objective="Same", checks="At least 5 names, traceable thresholds, verbatim evaluation, best operator"),
    "v8_4o": dict(
        name="ACE-Parsimony", code="v8",
        adds="Sentiment must add 0.002/month to stay, disjoint sides, cited per-condition rationale, search agenda",
        agents="Same five agents", tools="As ACE-Rulebook + per-condition edges, selection profile, ledger, agenda",
        rounds="3-10, as ACE-Rulebook", rule_format="JSON rulebook", objective="Same",
        checks="As ACE-Rulebook + parsimony, disjoint sides, quoted edges, textbook signs"),
    "v8_1round_4o": dict(
        name="ACE-Parsimony, 1 round", code="v8_1round", adds="Ablation: one round only (no iteration)",
        agents="Same five agents", tools="As ACE-Parsimony", rounds="Exactly 1", rule_format="JSON rulebook",
        objective="Same", checks="As ACE-Parsimony"),
    "v8_single_4o": dict(
        name="ACE-Parsimony, 1 generator", code="v8_single",
        adds="Ablation: one generator agent instead of the fundamentals + sentiment pair",
        agents="One generator (both domains) -> Reflector -> Curator; Evaluator", tools="As ACE-Parsimony",
        rounds="3-10, as ACE-Parsimony", rule_format="JSON rulebook", objective="Same", checks="As ACE-Parsimony"),
}
NAMES = {v: f["name"] for v, f in FRAMEWORKS.items()}
ITEMS = ["P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9"]
ITEM_NAMES = {"P1": "explore", "P2": "test", "P3": "trace", "P4": "tools", "P5": "integrate", "P6": "well-formed",
              "P7": "no look-ahead", "P8": "fidelity", "P9": "rationale"}


def _section(text: str, start: str, stop: str) -> str | None:
    m = re.search(rf"{start}.*?(?=\n\s*{stop}|\Z)", text, re.S)
    return m.group(0).strip() if m else None


def collect(variant: str, month: str) -> dict:
    """Everything shareable about one run (variant, YYYY-MM), read from data_local/."""
    from .b1_v2 import extract_unified
    d = GRID / variant / month
    meta = json.loads((d / "meta.json").read_text())
    text = next(d.glob("systematic_strategy_*.txt")).read_text()
    j = json.loads((d / "judge.json").read_text())
    o = json.loads((d / "oos.json").read_text())
    m = re.search(r"RULEBOOK JSON:\s*(\{.*?\})\s*$", text, re.M)
    hist = [{k: h.get(k) for k in ("round", "decision", "objective", "t", "positive_months", "avg_buy", "avg_sell",
                                   "ops", "BUY", "SELL")} for h in meta.get("ace_history") or []]
    return {
        "variant": variant, "month": month, "eval_date": meta["eval_date"],
        "training": [meta.get("training_start"), meta.get("training_end")],
        "rule": extract_unified(text),
        "rulebook_json": json.loads(m.group(1)) if m else None,
        "rationale": _section(text, r"4\. ECONOMIC RATIONALE", r"5\.") if m else None,
        "strategy_text": None if m else text.split("--- FINAL ZERO-SHOT STRATEGY ---")[0].strip()[:2500],
        "rounds": meta.get("rounds", meta.get("iterations")), "reverted_to_round": meta.get("reverted_to_round"),
        "history": hist,
        "gpt_tokens": sum((meta.get("usage") or {}).values()),
        "judge": {"items": [{"id": i["id"], "score": i["score"], "justification": i["justification"]}
                            for i in j["items"]],
                  "overall_score": j["overall_score"], "overall_summary": j.get("overall_summary"),
                  "weaknesses": j.get("weaknesses")},
        "oos": {k: o.get(k) for k in ("return_month", "n_buy", "n_sell", "buy_edge", "sell_short_edge", "long_short",
                                      "universe", "error")},
    }


def export() -> dict:
    runs = [collect(v, m[:7]) for v in FRAMEWORKS for m in MONTHS if (GRID / v / m[:7] / "judge.json").exists()]
    out = {"frameworks": FRAMEWORKS, "months": [m[:7] for m in MONTHS], "runs": runs}
    EXPORT.write_text(json.dumps(out, indent=1, default=float))
    return out


def load() -> dict:
    """The committed export (results/b1_frameworks.json)."""
    return json.loads(EXPORT.read_text())


def runs_table(E: dict) -> pd.DataFrame:
    """One row per run: judge scores and outcome."""
    rows = []
    for r in E["runs"]:
        sc = {i["id"]: i["score"] for i in r["judge"]["items"]}
        rows.append({"variant": r["variant"], "framework": NAMES[r["variant"]], "month": r["month"],
                     "rubric": sum(sc.values()), "overall": r["judge"]["overall_score"], **sc,
                     "long_short": r["oos"]["long_short"], "n_buy": r["oos"]["n_buy"], "n_sell": r["oos"]["n_sell"],
                     "empty_side": (r["oos"]["n_buy"] == 0) or (r["oos"]["n_sell"] == 0),
                     "rounds": r["rounds"], "gpt_tokens": r["gpt_tokens"],
                     "uses_sentiment": "avg_sentiment" in f"{r['rule']['BUY']} {r['rule']['SELL']}",
                     "variables": sorted(set(re.findall(r"\b(mve|bm|mom12m|avg_sentiment)\b",
                                                        f"{r['rule']['BUY']} {r['rule']['SELL']}")))})
    return pd.DataFrame(rows)


def sharpe(x) -> float:
    x = np.asarray(x, float)
    s = x.std(ddof=1)
    return float(x.mean() / s * np.sqrt(12)) if s > 0 else np.nan


def scoreboard(R: pd.DataFrame, costs: pd.DataFrame | None = None) -> pd.DataFrame:
    g = R.groupby("variant")
    T = pd.DataFrame({
        "framework": g.framework.first(), "months": g.size(),
        "rubric /18": g.rubric.mean(), "overall 0-2": g.overall.mean(),
        "mean L/S %/mo": g.long_short.mean() * 100, "Sharpe": g.long_short.apply(sharpe),
        "hit rate": g.long_short.apply(lambda s: (s > 0).mean()),
        "names BUY": g.n_buy.median(), "names SELL": g.n_sell.median(),
        "months empty side": g.empty_side.sum(), "uses sentiment": g.uses_sentiment.sum(),
        "rounds": g.rounds.mean()})
    if costs is not None:
        T["cost $/run"] = costs.groupby("variant").total_cost.mean()
    return T.loc[[v for v in FRAMEWORKS if v in T.index]].set_index("framework")


def card(E: dict, variant: str, month: str) -> dict:
    return next(r for r in E["runs"] if r["variant"] == variant and r["month"] == month)


def show_rulebook(E: dict, variant: str, month: str, rationale: bool = True) -> None:
    r = card(E, variant, month)
    print(f"{NAMES[variant]}  |  decision date {r['eval_date']}  |  training window {r['training'][0]} to "
          f"{r['training'][1]}  |  rounds {r['rounds']}"
          + (f" (kept round {r['reverted_to_round']})" if r["reverted_to_round"] else ""))
    print(f"  BUY  if {r['rule']['BUY']}\n  SELL if {r['rule']['SELL']}")
    if r["rulebook_json"]:
        print("  JSON rulebook:", json.dumps(r["rulebook_json"]))
    if r["history"]:
        print("  objective by round:", ", ".join(f"r{h['round']} {h['objective']:+.4f} ({h['decision']})"
                                              for h in r["history"] if h["objective"] is not None))
    if rationale and r["rationale"]:
        print("  " + r["rationale"].replace("\n", "\n  "))
    elif rationale and r["strategy_text"]:
        print("  (free-text strategy; first 1,500 characters)\n  " + r["strategy_text"][:1500].replace("\n", "\n  "))


def judge_table(E: dict, month: str) -> pd.DataFrame:
    """Frameworks x rubric items for one month."""
    rows = {}
    for v in FRAMEWORKS:
        r = card(E, v, month)
        sc = {f"{i['id']} {ITEM_NAMES[i['id']]}": i["score"] for i in r["judge"]["items"]}
        rows[NAMES[v]] = {**sc, "total /18": sum(sc.values()), "overall": r["judge"]["overall_score"]}
    return pd.DataFrame(rows).T


def portfolio(E: dict, variant: str, month: str) -> dict:
    """The names each side holds at the decision date, their characteristics and next-month leg returns.
    Needs the licensed databases (firm_data.db / sentiment_data.db, built from the CSVs on first use)."""
    from .b1_judge import cross_section
    from .b1_v2 import apply_rule
    r = card(E, variant, month)
    X = cross_section(r["eval_date"], "legacy").assign(datadate=r["eval_date"])
    X["size_pct"] = X.mve.rank(pct=True) * 100
    a = apply_rule(X, r["rule"]["BUY"], r["rule"]["SELL"]).merge(X.drop(columns=["ret_fwd_1", "datadate"]),
                                                                    on="ticker")
    u = a.ret_fwd_1.mean()
    sides = {}
    for side in ("buy", "sell"):
        s = a[a[side] == 1]
        sides[side.upper()] = {
            "names": len(s), "tickers": sorted(s.ticker.tolist()),
            "median size percentile": s.size_pct.median(), "median bm z": s.bm.median(),
            "median mom12m z": s.mom12m.median(), "with news": (s.news_count >= 1).mean() if len(s) else np.nan,
            # what this side adds to the long-short: BUY = its return minus the universe; SELL = the universe minus it
            "adds to next-month L/S %": ((s.ret_fwd_1.mean() - u) * (1 if side == "buy" else -1) * 100
                                         if len(s) else 0.0)}
    return {"universe": len(a), "universe return %": u * 100, **sides}


def portfolio_table(E: dict, month: str) -> pd.DataFrame:
    rows = {}
    for v in FRAMEWORKS:
        p = portfolio(E, v, month)
        for side in ("BUY", "SELL"):
            rows[(NAMES[v], side)] = {k: p[side][k] for k in p[side] if k != "tickers"}
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    e = export()
    print(f"wrote {EXPORT} ({len(e['runs'])} runs, {EXPORT.stat().st_size / 1e3:.0f} kB)")
