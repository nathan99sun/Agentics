"""Capacity experiment for benchmark (1): what more compute does to the rule and the portfolio of ONE agent.

`cap8_clean` runs one generator for exactly 8 ACE rounds per month on point-in-time data; everything is read off after
rounds 1..8. "kept" = the best valid rule so far by the in-window objective (what the system would trade if stopped
there); "curated" = the rule the Curator wrote in that round. Portfolios are equal-weighted, so the Herfindahl index of a
side is 1 / names. Specialist prediction (Van Nieuwerburgh & Veldkamp): names fall and HHI rises with capacity;
generalist: names rise and HHI falls.

    python -m benchmarks.b1_capacity
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from scipy import stats

from .b1_grid import GRID
from .b1_judge import cross_section
from .b1_v2 import apply_rule, long_short
from .common import RESULTS

VARS = ("mve", "bm", "mom12m", "avg_sentiment", "news_count")
ROUNDS = (1, 2, 4, 8)


def conditions(rule: str) -> list[str]:
    return re.findall(r"\b(" + "|".join(VARS) + r")\s*[<>]=?", rule or "")


def compute_by_round(d) -> dict[int, dict]:
    """Cumulative tokens and tool calls at the end of each round, from the log."""
    out, rnd, tok, calls = {}, 0, 0, 0
    for line in open(d / "trajectory.jsonl"):
        r = json.loads(line)
        if r["kind"] == "task_started":
            m = re.match(r"Round (\d+)", r["description"])
            if m:
                rnd = int(m.group(1))
            elif r["agent"] == "Final Strategy Evaluator":
                break
        if r["kind"] == "llm_call":
            u = r.get("usage") or {}
            tok += u.get("total_tokens") or (u.get("prompt_tokens", 0) + u.get("completion_tokens", 0))
        calls += r["kind"] == "tool_call" and not r.get("from_cache")
        out[rnd] = {"tokens": tok, "tool_calls": calls}
    return out


def describe(X: pd.DataFrame, buy: str, sell: str) -> dict:
    a = apply_rule(X, buy, sell)
    b, s = a.buy == 1, a.sell == 1
    ls = long_short(a.ret_fwd_1, b, s)
    nb, ns = int(b.sum()), int(s.sum())
    cb, cs = conditions(buy), conditions(sell)
    tilt = {f"tilt_{v}": (X[v][b.to_numpy()].mean() if nb else 0) - (X[v][s.to_numpy()].mean() if ns else 0) for v in ("mve", "bm", "mom12m")}
    return {"n_buy": nb, "n_sell": ns, "names": (nb + ns) / 2,
            "hhi": np.mean([1 / n for n in (nb, ns) if n]) if nb + ns else np.nan,
            "n_vars": len(set(cb) | set(cs)), "n_conditions": len(cb) + len(cs), "oos": ls["long_short"], **tilt}


def table(variant: str = "cap8_clean") -> pd.DataFrame:
    rows = []
    for d in sorted((GRID / variant).glob("20*")):
        if not (d / "oos.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        X = cross_section(meta["eval_date"]).assign(datadate=meta["eval_date"])
        used, best = compute_by_round(d), None
        for h in meta["ace_history"]:
            valid = h.get("objective") is not None and not h.get("problems") and h.get("BUY") and h.get("SELL")
            if valid and (best is None or h["objective"] > best["objective"] + 1e-12):
                best = h
            for kind, r in (("curated", h), ("kept", best)):
                if r is None or not r.get("BUY") or not r.get("SELL"):
                    continue
                rows.append({"month": d.name, "round": h["round"], "rule": kind, "from_round": r["round"], "BUY": r["BUY"],
                             "SELL": r["SELL"], "in_window": r["objective"], "names_in_window": (r["avg_buy"] + r["avg_sell"]) / 2,
                             **used.get(h["round"], {}), **describe(X, r["BUY"], r["SELL"])})
    return pd.DataFrame(rows)


def placebo(trials=(14, 30, 58, 107), draws: int = 1000, train: int = 12, seed: int = 0) -> pd.DataFrame:
    """No-LLM comparison: draw random rulebooks (1-2 conditions per side), keep the best in-window one that passes the
    pipeline's breadth check (>= 5 names a side on average, >= 1 every month). `trials` are the mean numbers of rulebooks
    the agent had scored after rounds 1, 2, 4, 8. If this concentrates like the agent, selection explains the result."""
    from .b1_evaluation import MONTHS, X, candidates, month_ends
    rng = np.random.default_rng(seed)
    first = (pd.Timestamp(MONTHS[0]) - pd.offsets.MonthEnd(train)).strftime("%Y-%m-%d")
    all_m = month_ends(first, MONTHS[-1])
    edge, n, ret = [], [], []
    for ev in all_m:
        M, _, _ = candidates(ev)
        r = X(ev).ret_fwd_1.values
        k = M.sum(1)
        n.append(k)
        edge.append((M @ (r - r.mean())) / np.maximum(k, 1))
    edge, n, rows = np.array(edge), np.array(n), []
    for t in range(train, len(all_m)):
        tr = slice(t - train, t)
        ok = np.flatnonzero((n[tr].mean(0) >= 5) & (n[tr].min(0) >= 1))
        m = edge[tr].mean(0)
        b, s = rng.choice(ok, (draws, max(trials))), rng.choice(ok, (draws, max(trials)))
        obj = m[b] - m[s]
        for rnd, K in zip(ROUNDS, trials):
            i = obj[:, :K].argmax(1)
            bb, ss = b[np.arange(draws), i], s[np.arange(draws), i]
            nb, ns = n[t][bb], n[t][ss]
            rows.append({"month": all_m[t][:7], "round": rnd, "rulebooks": K, "names": ((nb + ns) / 2).mean(),
                         "names_in_window": ((n[tr].mean(0)[bb] + n[tr].mean(0)[ss]) / 2).mean(),
                         "hhi": ((1 / np.maximum(nb, 1) + 1 / np.maximum(ns, 1)) / 2).mean(),
                         "in_window": obj[np.arange(draws), i].mean(), "oos": (edge[t][bb] - edge[t][ss]).mean()})
    return pd.DataFrame(rows)


def main():
    t = table()
    t.to_csv(RESULTS / "b1_capacity.csv", index=False)
    cols = ["tokens", "tool_calls", "names", "names_in_window", "hhi", "n_vars", "n_conditions", "in_window", "oos",
            "tilt_mve", "tilt_bm", "tilt_mom12m"]
    for kind in ("kept", "curated"):
        k = t[t.rule == kind]
        full = k.groupby("month")["round"].nunique()
        print(f"\n{kind}: months {k.month.nunique()}, with all 8 rounds {int((full == 8).sum())}")
        print(k[k["round"].isin(ROUNDS)].groupby("round")[cols].mean().round(4).to_string())
        print("paired change, round 1 to round 8 (Wilcoxon p, months that changed):")
        for c in ("names", "names_in_window", "hhi", "n_vars", "n_conditions", "in_window", "oos"):
            p = k.pivot(index="month", columns="round", values=c).dropna(subset=[1, 8])
            x = p[8] - p[1]
            moved = int((x.abs() > 1e-9).sum())
            pv = stats.wilcoxon(x[x.abs() > 1e-9]).pvalue if moved >= 5 else np.nan
            print(f"  {c:16s} mean {x.mean():+.4f}  median {x.median():+.4f}  up {int((x > 1e-9).sum())} down {int((x < -1e-9).sum())}  p {pv:.3f}")
    p = placebo()
    p.to_csv(RESULTS / "b1_capacity_placebo.csv", index=False)
    print("\nplacebo, best of K random rulebooks:")
    print(p.groupby("round")[["rulebooks", "names", "names_in_window", "hhi", "in_window", "oos"]].mean().round(4).to_string())
    k = t[t.rule == "kept"]
    print("\nround the final kept rule came from:", k[k["round"] == 8].from_round.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
