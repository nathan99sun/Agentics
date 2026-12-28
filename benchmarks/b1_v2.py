"""Benchmark (1), v2 arm: the revised arm plus the three changes Nathan and Xilin agreed on 2026-12-18.

  sell_sign     Every backtest number is signed so that POSITIVE = GOOD. BUY edge = BUY - universe; SELL (short) edge =
                universe - SELL ("+0.09 means shorting the SELL names earned 9 points more than the universe");
                LONG-SHORT = BUY - SELL. Round 2 showed the agents reading "SELL minus universe > 0" as support for a
                SELL rule.
  window_lock   Every tool sees only the 12-month training window: raw SQL views and condition testers refuse dates
                before the window start (and, as in the revised arm, after the phase cutoff). The backtest tools take
                no dates at all and always run on the window. Round 2 had a backtest on 2022-06..2023-06.
  objective     One number to maximize: the mean monthly LONG-SHORT return of the unified rule over the training
                window (a side that selects no names contributes 0 that month, i.e. it is replaced by the universe).
                A combined-rule backtest tool is given to the generators, the Reflector (which must use it at least
                twice per round: current rule + candidate) and the Curator. After every round the code scores the
                curated unified rule and shows the score history to the next round. The Curator ends each rulebook
                with DECISION: CONTINUE / STOP; STOP is honoured from round `min_rounds`, and `max_rounds` is the cap.

Everything else (prompts, agents, anonymized examples, generator backtest guardrail, zero-shot step) is the revised arm's.
"""
from __future__ import annotations

import re
import sqlite3

import numpy as np
import pandas as pd

from .b1_ace_pipeline import MODEL
from .b1_judge import join_fenced_rules
from .b1_revised import ALL_FIXES, FUND_VARS, SENT_VARS, _ro, revised_namespace

V2_FIXES = (*ALL_FIXES, "sell_sign", "window_lock", "objective")
# v3 (Claude's proposal after the v2 pilot, 2026-12-18; aimed at the rubric items v2 still missed):
#   explore        describe_variables (in-window percentiles) and threshold_grid (one variable at its percentile cutoffs)
#   integrate      compare_integrations (fundamentals only / sentiment only / AND / OR); the Reflector must call it
#   no_repeats     a repeated backtest returns the earlier result and does not count; a ledger of tested unified rules
#   tested_final   the Curator's unified rule must have been backtested exactly as written (guardrail)
#   keep_best      the code returns the best-scoring curated rulebook if a later round scored lower
V3_FIXES = (*V2_FIXES, "explore", "integrate", "no_repeats", "tested_final", "keep_best")
# v4 (2026-12-18, aimed at the rubric items v2/v3 still scored 1 or 0 on: P3, P4, P5, P6, P8, P9; max_rounds 10):
#   fidelity        the zero-shot step must reproduce the curated unified rule verbatim (guardrail)
#   both_domains    each side of the unified rule uses a fundamental and a sentiment variable; compare_integrations
#                   adds "veto" structures (one domain selects, the other vetoes) next to AND / OR
#   coverage        each side selects >= MIN_NAMES names on average and at least one name in every training month
#   provenance      every number in the unified rule is (within rounding) a value printed by describe_variables or
#                   threshold_grid; the Curator lists where each threshold came from
#   cited_rationale the rationale quotes the in-window objective of the final rule
#   explore_once    describe_variables runs once; afterwards its output is part of every task description
#   converge        after min_rounds, the loop also stops when PATIENCE rounds bring no gain (> 1bp) in the objective
V4_FIXES = (*V3_FIXES, "fidelity", "both_domains", "coverage", "provenance", "cited_rationale", "explore_once", "converge")
V5_FIXES = (*V4_FIXES, "null_safe", "overlay_search", "decision_counts", "full_ledger", "honest_rationale")
# v5 (2026-12-18, after the first v4 judge: P5/P6 fake sentiment veto relying on NULLs, P4 repeated identical calls,
#   P8 Evaluator mis-combining two counts, P9 misquoted / incomplete rationale):
#   null_safe       a rule may not depend on how firms without news (avg_sentiment NULL) are treated: its selection
#                   must be the same with NULL and with any filled-in sentiment value for those firms
#   overlay_search  tool: for a fundamental rule, every sentiment overlay family (sentiment filter, sentiment veto,
#                   news-attention filter) at percentile cutoffs, with the change in the objective vs fundamentals only
#   decision_counts tool for the Evaluator: BUY / SELL counts of the unified rule on the decision date (no returns)
#   full_ledger     every analysis already run (grids, integration comparisons, overlay searches, backtests) is listed in
#                   each task, and an identical repeat of any of them is refused
#   honest_rationale the rationale states the fundamentals-only objective next to the final one and the mechanism of
#                   each leg; if sentiment did not help in any structure tested, it says so
MIN_NAMES = 5
PATIENCE = 2          # v4 convergence: stop after this many rounds without a gain of more than 1bp
ALL_VARS = (*FUND_VARS, *SENT_VARS)
_KW = {"AND", "OR", "NOT", "and", "or", "not", "abs", "ABS"}
_NUM_RE = re.compile(r"(?<![A-Za-z_0-9.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")

SIGN_NOTE = ("SIGN CONVENTION (all edges are POSITIVE when the rule works): BUY edge = BUY return - universe return. "
             "SELL (short) edge = universe return - SELL return, i.e. what SHORTING the SELL names earned relative to "
             "the universe: +0.09 means shorting them earned 9 percentage points; a NEGATIVE SELL edge means the SELL "
             "names beat the market and the SELL rule LOST money. LONG-SHORT = BUY return - SELL return = BUY edge + "
             "SELL edge; this is the OBJECTIVE to maximize. In a month where a side selects no names, that side's edge is 0.")

OBJECTIVE_NOTE = ("OBJECTIVE: maximize the mean monthly LONG-SHORT return (BUY return - SELL return) of the UNIFIED "
                  "rule over the 12-month training window, as reported by backtest_combined_rule. A rule whose "
                  "LONG-SHORT is not positive has no edge. Prefer rules that select names in most months.")


# ---------------------------------------------------------------------------------------------------------------
# Panel and signed statistics
# ---------------------------------------------------------------------------------------------------------------
_PANEL: dict = {}


def panel(start: str, end: str) -> pd.DataFrame:
    """Month-end cross-sections in [start, end]: mve, bm, mom12m, trailing-30-day avg_sentiment / news_count (as in
    test_sentiment_condition; firms without news have news_count 0 and no avg_sentiment), and ret_fwd_1. Cached."""
    key = (start, end)
    if key in _PANEL:
        return _PANEL[key]
    fc = _ro("firm_data.db")
    f = pd.read_sql_query("SELECT datadate, ticker, mve, bm, mom12m, ret_fwd_1 FROM firms "
                          "WHERE datadate BETWEEN ? AND ? AND ret_fwd_1 IS NOT NULL", fc, params=[start, end])
    fc.close()
    if f.empty:
        _PANEL[key] = f
        return f
    lo = (pd.Timestamp(f.datadate.min()) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    sc = _ro("sentiment_data.db")
    n = pd.read_sql_query("SELECT date, ticker, event_sentiment_score FROM ravenpack WHERE date BETWEEN ? AND ?",
                          sc, params=[lo, f.datadate.max()])
    sc.close()
    n["date"] = pd.to_datetime(n.date)
    parts = []
    for t, g in f.groupby("datadate"):
        e = pd.Timestamp(t)
        w = n[(n.date >= e - pd.Timedelta(days=30)) & (n.date <= e)]
        a = w.groupby("ticker").event_sentiment_score.agg(avg_sentiment="mean", news_count="size").reset_index()
        g = g.merge(a, on="ticker", how="left")
        g["news_count"] = g.news_count.fillna(0).astype(int)
        parts.append(g)
    _PANEL[key] = pd.concat(parts, ignore_index=True)
    return _PANEL[key]


def apply_rule(frame: pd.DataFrame, buy: str, sell: str) -> pd.DataFrame:
    """Evaluate BUY / SELL conditions with SQLite semantics (a comparison with NULL is false)."""
    con = sqlite3.connect(":memory:")
    frame.to_sql("x", con, index=False)
    out = pd.read_sql_query(f"SELECT datadate, ticker, ret_fwd_1, CASE WHEN ({buy}) THEN 1 ELSE 0 END AS buy, "
                            f"CASE WHEN ({sell}) THEN 1 ELSE 0 END AS sell FROM x", con)
    con.close()
    return out


def long_short(ret: pd.Series, buy: pd.Series, sell: pd.Series) -> dict:
    """One month: signed edges and the long-short return. An empty side contributes 0 (it is the universe)."""
    u = ret.mean()
    b_edge = ret[buy].mean() - u if buy.any() else 0.0
    s_edge = u - ret[sell].mean() if sell.any() else 0.0
    return {"n_buy": int(buy.sum()), "n_sell": int(sell.sum()), "buy_edge": b_edge, "sell_short_edge": s_edge,
            "long_short": b_edge + s_edge, "universe": u}


def monthly(df: pd.DataFrame) -> pd.DataFrame:
    rows = [{"month_end": d, **long_short(g.ret_fwd_1, g.buy == 1, g.sell == 1)} for d, g in df.groupby("datadate")]
    return pd.DataFrame(rows)


def _stat(x: pd.Series) -> str:
    x = x.dropna()
    if len(x) < 2 or x.std(ddof=1) == 0:
        return f"mean {x.mean():+.4f} (n={len(x)})"
    t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    return f"mean {x.mean():+.4f}, t {t:+.2f}, positive in {int((x > 0).sum())}/{len(x)} months"


def signed_table(m: pd.DataFrame) -> str:
    out = [SIGN_NOTE, "",
           f"Window: {m.month_end.min()} .. {m.month_end.max()} ({len(m)} month-ends); returns are next-month returns.",
           f"Avg names per month: BUY {m.n_buy.mean():.1f}, SELL {m.n_sell.mean():.1f}; "
           f"months with no BUY names: {(m.n_buy == 0).sum()}, with no SELL names: {(m.n_sell == 0).sum()}",
           f"BUY edge (long)      : {_stat(m.buy_edge)}",
           f"SELL edge (short)    : {_stat(m.sell_short_edge)}",
           f"LONG-SHORT objective : {_stat(m.long_short)}",
           "", m.drop(columns="universe").round(4).to_string(index=False)]
    return "\n".join(out)


def _norm(c: str) -> str:
    return re.sub(r"\s+", " ", str(c or "")).strip().lower().strip("()")


V3_NOTE = ("\nPROCESS RULES: start from the data (describe_variables; threshold_grid for each variable you use) and "
           "choose every threshold from a grid or backtest result you can cite. Decide AND vs OR (or which leg to "
           "keep) from compare_integrations. Do not repeat a backtest. Any rationale must cite the numbers that "
           "support it. The code keeps the best-scoring rulebook across rounds, so a change that lowers the "
           "objective is never kept.")


V4_NOTE = ("\nv4 RULES (checked by code; the Curator's rulebook is rejected otherwise):\n"
           "- Each side of the unified rule (BUY and SELL) uses at least one fundamental variable (mve, bm, mom12m) "
           "AND at least one sentiment variable (avg_sentiment, news_count). Pick the structure (AND, OR, or a veto: "
           "one domain selects and the other removes names) from compare_integrations, citing its numbers.\n"
           f"- Each side selects at least {MIN_NAMES} names per month on average and at least one name in EVERY "
           "training month.\n"
           "- Every number in the unified rule must be a value printed by describe_variables or threshold_grid (a "
           "percentile cutoff); no round numbers made up.\n"
           "- Section 4 (rationale) quotes the in-window LONG-SHORT objective of the final rule, its t-statistic and "
           "names per side, and every claim in it refers to a number from a tool output in this run. No generic "
           "statements.\n"
           "- Section 5 (THRESHOLD PROVENANCE) lists each threshold with the tool and row it came from.\n"
           "- Tool budget: plan first, then test; do not call a tool for something already in this description.")


V5_NOTE = ("\nv5 RULES: (a) Firms without news have NO avg_sentiment (NULL). Every avg_sentiment condition must be "
           "written so it does not depend on that: put it inside a group with news_count >= 1, e.g. "
           "'(news_count >= 1 AND avg_sentiment > X)' or 'NOT (news_count >= 1 AND avg_sentiment < X)'. The code rejects "
           "rules whose selection changes when those NULLs are filled in. (b) To decide how sentiment enters, call "
           "overlay_search once per fundamental rule: it reports every sentiment overlay and its change in the "
           "objective versus fundamentals only. (c) Never repeat an analysis listed under ANALYSES ALREADY RUN. "
           "(d) Section 4 states the fundamentals-only objective next to the final objective, the economic mechanism of "
           "each leg, and, if no sentiment overlay raised the objective, says so plainly and explains why the chosen "
           "overlay is still used (e.g. it costs least).")


def null_sensitive(buy: str, sell: str, start: str, end: str) -> list[str]:
    """Sides whose selection changes when avg_sentiment of firms without news (NULL) is replaced by -9, 0 or 9."""
    P = panel(start, end)
    base = apply_rule(P, buy, sell)
    out = set()
    for fill in (-9.0, 0.0, 9.0):
        Q = P.copy()
        Q.loc[Q.avg_sentiment.isna(), "avg_sentiment"] = fill
        alt = apply_rule(Q, buy, sell)
        out |= {side.upper() for side in ("buy", "sell") if (alt[side].values != base[side].values).any()}
    return sorted(out)


def decision_frame(eval_date: str) -> pd.DataFrame:
    """Decision-date cross-section without returns, sentiment as in panel()."""
    fc = _ro("firm_data.db")
    f = pd.read_sql_query("SELECT ticker, mve, bm, mom12m FROM firms WHERE datadate = ?", fc, params=[eval_date])
    fc.close()
    e = pd.Timestamp(eval_date)
    sc = _ro("sentiment_data.db")
    a = pd.read_sql_query("SELECT ticker, AVG(event_sentiment_score) AS avg_sentiment, COUNT(*) AS news_count "
                          "FROM ravenpack WHERE date BETWEEN ? AND ? GROUP BY ticker", sc,
                          params=[(e - pd.Timedelta(days=30)).strftime("%Y-%m-%d"), e.strftime("%Y-%m-%d")])
    sc.close()
    x = f.merge(a, on="ticker", how="left")
    x["news_count"] = x.news_count.fillna(0).astype(int)
    return x


def numbers(text: str) -> list[float]:
    return [float(x) for x in _NUM_RE.findall(str(text))]


def traced(x: float, seen) -> bool:
    return any(abs(x - y) <= max(0.0051, 0.01 * abs(y)) for y in seen)


def _check(cond: str, allowed) -> str | None:
    names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", cond or "")) - _KW
    bad = sorted(names - set(allowed))
    if not (cond or "").strip():
        return "Error: empty condition."
    return f"Error: unknown variable(s) {bad}; use only {list(allowed)}." if bad else None


def score_rule(buy: str, sell: str, start: str, end: str) -> dict:
    """The objective of a unified rule over a window (used by the tools and by the loop)."""
    for c in (buy, sell):
        if (e := _check(c, ALL_VARS)):
            return {"error": e}
    m = monthly(apply_rule(panel(start, end), buy, sell))
    ls = m.long_short
    t = ls.mean() / (ls.std(ddof=1) / np.sqrt(len(ls))) if len(ls) > 1 and ls.std(ddof=1) > 0 else np.nan
    return {"objective": float(ls.mean()), "t": float(t), "positive_months": int((ls > 0).sum()), "months": len(ls),
            "avg_buy": float(m.n_buy.mean()), "avg_sell": float(m.n_sell.mean()), "table": m}


# ---------------------------------------------------------------------------------------------------------------
# Rule extraction from a rulebook
# ---------------------------------------------------------------------------------------------------------------
def extract_unified(text: str) -> dict:
    """BUY/SELL of the unified rule (section 3) of a rulebook or final strategy; tolerant of bullets and backticks."""
    text = str(text).split("--- FINAL ZERO-SHOT STRATEGY ---")[-1]
    m = re.search(r"UNIFIED BOOLEAN INTEGRATION RULE.*?(?=\n\s*(?:#+\s*)?\**\s*4\.|\Z)", text, re.S | re.I)
    block = join_fenced_rules(m.group(0) if m else text)
    rule = {}
    for side in ("BUY", "SELL"):
        mm = re.search(rf"\**{side}\**\s+if\s*\**\s*:?\s*\**\s*`?(.+?)`?\s*$", block, re.I | re.M)
        rule[side] = mm.group(1).strip().strip("`*").rstrip(".").strip() if mm else None
    return rule


def decision(text: str) -> str:
    d = re.findall(r"DECISION\s*:?\s*\**\s*(CONTINUE|STOP)", str(text), re.I)
    return d[-1].upper() if d else "CONTINUE"


# ---------------------------------------------------------------------------------------------------------------
# Namespace
# ---------------------------------------------------------------------------------------------------------------
def v2_namespace(model: str = MODEL, calls_per_minute: int = 60, min_tests: int = 3,
                 min_rounds: int = 3, max_rounds: int = 6, reflector_tests: int = 2, v3: bool = False,
                 v4: bool = False, v5: bool = False) -> dict:
    """v3=True adds V3_FIXES, v4=True adds V3_FIXES and V4_FIXES, v5=True also V5_FIXES (see the comments at the top)."""
    v4 = v4 or v5
    v3 = v3 or v4
    ns = revised_namespace(model, calls_per_minute, ALL_FIXES, min_tests)
    tool, rate_limit, S = ns["tool"], ns["rate_limit"], ns["PIPELINE_STATE"]
    S.update(fixes=list(V5_FIXES if v5 else V4_FIXES if v4 else V3_FIXES if v3 else V2_FIXES), ace_history=[], min_rounds=min_rounds,
             max_rounds=max_rounds, tested={}, reverted_to_round=None, seen_numbers=set(), describe_text=None)
    S["backtests"]["backtest_combined_rule"] = 0
    S["backtests"]["compare_integrations"] = 0

    def _bt(buy, sell, allowed, name, title):
        if not S["allow_returns"]:
            return "SECURITY BLOCK: forward returns are not available during zero-shot evaluation."
        for c in (buy, sell):
            if (e := _check(c, allowed)):
                return e
        key = (name, _norm(buy), _norm(sell))
        if v3 and key in S["tested"]:
            return (f"ALREADY TESTED in round {S['tested'][key]['round']} (this repeat does not count as a new test): "
                    f"{S['tested'][key]['summary']}. Test a different candidate.")
        try:
            start, end = S["window"]
            m = monthly(apply_rule(panel(start, end), buy, sell))
            S["backtests"][name] += 1
            ls = m.long_short
            S["tested"][key] = {"round": S.get("round"), "objective": float(ls.mean()),
                                "summary": f"LONG-SHORT mean {ls.mean():+.4f}, avg BUY {m.n_buy.mean():.1f} / SELL {m.n_sell.mean():.1f} names"}
            return f"{title}\nBUY if: {buy}\nSELL if: {sell}\n" + signed_table(m)
        except Exception as e:
            return f"Error in backtest: {e}"

    doc_tail = (" It always runs on the 12-month training window (no dates to choose). " + SIGN_NOTE)

    @tool("backtest_fundamental_rule")
    @rate_limit
    def backtest_fundamental_rule(buy_condition: str, sell_condition: str) -> str:
        """Backtest a candidate BUY/SELL rule on mve, bm, mom12m against one-month forward returns. Each month-end of
        the training window, the rule is applied to the S&P 500 cross-section and the next-month returns of the BUY
        names, SELL names and the universe are compared. Pass only conditions, e.g. buy_condition='bm > X1 AND mom12m > X2'."""
        return _bt(buy_condition, sell_condition, FUND_VARS, "backtest_fundamental_rule", "Fundamental rule backtest")

    @tool("backtest_sentiment_rule")
    @rate_limit
    def backtest_sentiment_rule(buy_condition: str, sell_condition: str) -> str:
        """Backtest a candidate BUY/SELL rule on trailing-30-day avg_sentiment and news_count against one-month forward
        returns (firms with no news have news_count = 0 and no avg_sentiment). Each month-end of the training window,
        the rule is applied to the S&P 500 cross-section and next-month returns are compared."""
        return _bt(buy_condition, sell_condition, SENT_VARS, "backtest_sentiment_rule", "Sentiment rule backtest")

    @tool("backtest_combined_rule")
    @rate_limit
    def backtest_combined_rule(buy_condition: str, sell_condition: str) -> str:
        """Backtest a UNIFIED BUY/SELL rule that may use mve, bm, mom12m, avg_sentiment and news_count together, against
        one-month forward returns over the training window. Its LONG-SHORT line is the objective to maximize."""
        return _bt(buy_condition, sell_condition, ALL_VARS, "backtest_combined_rule", "Combined (unified) rule backtest")

    for t in (backtest_fundamental_rule, backtest_sentiment_rule, backtest_combined_rule):
        t.description += doc_tail
    T = {t.name: t for t in (backtest_fundamental_rule, backtest_sentiment_rule, backtest_combined_rule)}

    if v3:
        @tool("describe_variables")
        @rate_limit
        def describe_variables() -> str:
            """Distributions of mve, bm, mom12m, avg_sentiment and news_count over the training window (pooled
            month-end cross-sections; avg_sentiment only for firms with news). Use it to choose thresholds that select
            a sensible number of names."""
            if v4 and S["describe_text"]:
                return "ALREADY SHOWN: the distributions are in your task description (VARIABLE DISTRIBUTIONS)."
            start, end = S["window"]
            P = panel(start, end)
            qs = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
            rows = {v: P[v].dropna().quantile(qs) for v in ALL_VARS}
            D = pd.DataFrame(rows).T
            D.columns = [f"p{int(q * 100)}" for q in qs]
            nc = P.groupby("datadate").apply(lambda g: pd.Series({f"news_count>={k}": (g.news_count >= k).sum()
                                                                  for k in (1, 3, 5, 10, 15)}))
            out = (f"Training window {start} .. {end}: {P.datadate.nunique()} month-ends, ~{len(P) / P.datadate.nunique():.0f} "
                   f"firms each.\nPercentiles:\n{D.round(3).to_string()}\n\nAverage number of firms per month-end "
                   f"with at least k news items in the trailing 30 days:\n{nc.mean().round(1).to_string()}")
            S["seen_numbers"].update(numbers(D.round(3).to_string()) + [1, 3, 5, 10, 15])
            S["describe_text"] = S["describe_text"] or out
            return out

        @tool("threshold_grid")
        @rate_limit
        def threshold_grid(variable: str, filter_condition: str = "") -> str:
            """Backtest one variable at its own percentile cutoffs over the training window. For each percentile p in
            50..95 it reports BUY = variable above its p-th percentile (BUY edge) and SELL = variable below its
            (100-p)-th percentile (SELL short edge), with names per month and t-statistics. Optional filter_condition
            (e.g. 'news_count >= 3') is applied to both sides first. Use it to choose thresholds from evidence."""
            if not S["allow_returns"]:
                return "SECURITY BLOCK: forward returns are not available during zero-shot evaluation."
            if variable not in ALL_VARS:
                return f"Error: variable must be one of {list(ALL_VARS)}."
            if filter_condition and (e := _check(filter_condition, ALL_VARS)):
                return e
            key = ("threshold_grid", variable, _norm(filter_condition))
            if key in S["tested"]:
                return f"ALREADY TESTED in round {S['tested'][key]['round']}: {S['tested'][key]['summary']}"
            start, end = S["window"]
            P = panel(start, end)
            flt = f"({filter_condition}) AND " if filter_condition else ""
            out = []
            for p in (50, 60, 70, 80, 90, 95):
                hi, lo = P[variable].dropna().quantile(p / 100), P[variable].dropna().quantile(1 - p / 100)
                m = monthly(apply_rule(P, f"{flt}{variable} > {hi:.4g}", f"{flt}{variable} < {lo:.4g}"))
                tb = lambda x: x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if x.std(ddof=1) > 0 else np.nan
                out.append({"pct": p, "buy_if": f"{variable} > {hi:.4g}", "sell_if": f"{variable} < {lo:.4g}",
                            "n_buy": round(m.n_buy.mean(), 1), "buy_edge": round(m.buy_edge.mean(), 4), "t_buy": round(tb(m.buy_edge), 2),
                            "n_sell": round(m.n_sell.mean(), 1), "sell_edge": round(m.sell_short_edge.mean(), 4),
                            "t_sell": round(tb(m.sell_short_edge), 2), "long_short": round(m.long_short.mean(), 4)})
            G = pd.DataFrame(out)
            best = G.loc[G.long_short.idxmax()]
            S["tested"][key] = {"round": S.get("round"), "summary": f"best long_short {best.long_short:+.4f} at p{best.pct} ({best.buy_if} / {best.sell_if})"}
            S["seen_numbers"].update(numbers(" ".join(G.buy_if) + " " + " ".join(G.sell_if)))
            S["backtests"]["backtest_fundamental_rule" if variable in FUND_VARS else "backtest_sentiment_rule"] += 1
            return (f"Threshold grid for {variable}{' with filter ' + filter_condition if filter_condition else ''} "
                    f"({start} .. {end}).\n{SIGN_NOTE}\n\n{G.to_string(index=False)}")

        @tool("compare_integrations")
        @rate_limit
        def compare_integrations(fund_buy: str, fund_sell: str, sent_buy: str, sent_sell: str) -> str:
            """Evidence for HOW to combine the fundamental and sentiment rules. Backtests over the training window:
            fundamentals only, sentiment only, AND (both must agree) and OR (either fires), and reports the LONG-SHORT
            objective, names per month and how often the two legs select the same names."""
            if not S["allow_returns"]:
                return "SECURITY BLOCK: forward returns are not available during zero-shot evaluation."
            for c in (fund_buy, fund_sell):
                if (e := _check(c, FUND_VARS)):
                    return e
            for c in (sent_buy, sent_sell):
                if (e := _check(c, SENT_VARS)):
                    return e
            ckey = ("compare_integrations", *map(_norm, (fund_buy, fund_sell, sent_buy, sent_sell)))
            if v5 and ckey in S["tested"]:
                return (f"ALREADY RUN in round {S['tested'][ckey]['round']} with these exact inputs: "
                        f"{S['tested'][ckey]['summary']}. Use that result; do not repeat it.")
            start, end = S["window"]
            P = panel(start, end)
            combos = {"fundamentals only": (fund_buy, fund_sell), "sentiment only": (sent_buy, sent_sell),
                      "AND": (f"({fund_buy}) AND ({sent_buy})", f"({fund_sell}) AND ({sent_sell})"),
                      "OR": (f"({fund_buy}) OR ({sent_buy})", f"({fund_sell}) OR ({sent_sell})")}
            if v4:   # firms without news have news_count 0, so the sentiment veto never removes them
                combos["fundamentals, sentiment veto"] = (f"({fund_buy}) AND NOT (news_count >= 1 AND ({sent_sell}))",
                                                          f"({fund_sell}) AND NOT (news_count >= 1 AND ({sent_buy}))")
                combos["sentiment, fundamentals veto"] = (f"({sent_buy}) AND NOT ({fund_sell})",
                                                          f"({sent_sell}) AND NOT ({fund_buy})")
            rows = []
            for k, (b, s_) in combos.items():
                m = monthly(apply_rule(P, b, s_))
                ls = m.long_short
                t = ls.mean() / (ls.std(ddof=1) / np.sqrt(len(ls))) if ls.std(ddof=1) > 0 else np.nan
                rows.append({"structure": k, "long_short": round(ls.mean(), 4), "t": round(t, 2),
                             "positive_months": f"{int((ls > 0).sum())}/{len(ls)}", "avg_buy": round(m.n_buy.mean(), 1),
                             "avg_sell": round(m.n_sell.mean(), 1)})
                if v4:
                    rows[-1].update(min_buy=int(m.n_buy.min()), min_sell=int(m.n_sell.min()))
                S["tested"][("backtest_combined_rule", _norm(b), _norm(s_))] = {
                    "round": S.get("round"), "objective": float(ls.mean()),
                    "summary": f"LONG-SHORT mean {ls.mean():+.4f} ({k})"}
            S["backtests"]["compare_integrations"] += 1
            if v5:
                best = max(rows, key=lambda r_: r_["long_short"])
                S["tested"][ckey] = {"round": S.get("round"), "objective": float("nan"),
                                     "summary": f"best structure '{best['structure']}' {best['long_short']:+.4f}"}
            txt = f"Integration comparison ({start} .. {end}).\n{SIGN_NOTE}\n\n{pd.DataFrame(rows).to_string(index=False)}"
            if v4:
                txt += "\n\nExact unified rules tested above (copy one verbatim to adopt it):\n" + "\n".join(
                    f"- {k}: BUY if: {b} | SELL if: {s_}" for k, (b, s_) in combos.items())
            return txt

        T.update(describe_variables=describe_variables, threshold_grid=threshold_grid,
                 compare_integrations=compare_integrations)

    if v5:
        @tool("overlay_search")
        @rate_limit
        def overlay_search(fund_buy: str, fund_sell: str) -> str:
            """For a fundamental BUY/SELL rule, backtest every sentiment overlay over the training window and report
            the change in the LONG-SHORT objective versus fundamentals only. Families (each at percentile cutoffs of
            avg_sentiment among firms with news): FILTER (keep only names whose sentiment agrees), VETO (drop names
            whose sentiment clearly disagrees) and ATTENTION (keep only names with news). All overlays are NULL-safe.
            Lists the exact unified rules so one can be adopted verbatim."""
            if not S["allow_returns"]:
                return "SECURITY BLOCK: forward returns are not available during zero-shot evaluation."
            for c in (fund_buy, fund_sell):
                if (e := _check(c, FUND_VARS)):
                    return e
            okey = ("overlay_search", _norm(fund_buy), _norm(fund_sell))
            if okey in S["tested"]:
                return (f"ALREADY RUN in round {S['tested'][okey]['round']} for this fundamental rule: "
                        f"{S['tested'][okey]['summary']}. Use that result.")
            start, end = S["window"]
            P = panel(start, end)
            q = lambda p: float(f"{P.avg_sentiment.dropna().quantile(p / 100):.4g}")
            fb, fs = f"({fund_buy})", f"({fund_sell})"
            cand = {"fundamentals only": (fund_buy, fund_sell)}
            for p in (30, 50, 70):
                cand[f"FILTER p{p}/p{100 - p}"] = (f"{fb} AND (news_count >= 1 AND avg_sentiment > {q(p)})",
                                                   f"{fs} AND (news_count >= 1 AND avg_sentiment < {q(100 - p)})")
            for p in (10, 20, 30):
                cand[f"VETO p{p}/p{100 - p}"] = (f"{fb} AND NOT (news_count >= 1 AND avg_sentiment < {q(p)})",
                                                 f"{fs} AND NOT (news_count >= 1 AND avg_sentiment > {q(100 - p)})")
            for k in (1, 3):
                cand[f"ATTENTION news_count>={k}"] = (f"{fb} AND news_count >= {k}", f"{fs} AND news_count >= {k}")
            rows, base = [], None
            for name, (b, s_) in cand.items():
                m = monthly(apply_rule(P, b, s_))
                ls = m.long_short
                t = ls.mean() / (ls.std(ddof=1) / np.sqrt(len(ls))) if ls.std(ddof=1) > 0 else np.nan
                base = ls.mean() if base is None else base
                rows.append({"overlay": name, "long_short": round(ls.mean(), 4), "vs_fund_only": round(ls.mean() - base, 4),
                             "t": round(t, 2), "avg_buy": round(m.n_buy.mean(), 1), "min_buy": int(m.n_buy.min()),
                             "avg_sell": round(m.n_sell.mean(), 1), "min_sell": int(m.n_sell.min())})
                S["tested"][("backtest_combined_rule", _norm(b), _norm(s_))] = {
                    "round": S.get("round"), "objective": float(ls.mean()), "summary": f"LONG-SHORT mean {ls.mean():+.4f} ({name})"}
                S["seen_numbers"].update(numbers(b + " " + s_))
            G = pd.DataFrame(rows)
            best = G.iloc[1:].loc[G.iloc[1:].long_short.idxmax()]
            S["tested"][okey] = {"round": S.get("round"), "objective": float("nan"),
                                 "summary": f"fundamentals only {base:+.4f}; best overlay '{best.overlay}' {best.long_short:+.4f}"}
            S["backtests"]["compare_integrations"] += 1
            return (f"Sentiment overlay search ({start} .. {end}) for fundamental rule BUY if: {fund_buy} | SELL if: "
                    f"{fund_sell}.\n{SIGN_NOTE}\n\n{G.to_string(index=False)}\n\nExact unified rules (copy one verbatim "
                    "to adopt it):\n" + "\n".join(f"- {k}: BUY if: {b} | SELL if: {s_}" for k, (b, s_) in cand.items()))

        @tool("count_unified_rule")
        @rate_limit
        def count_unified_rule(buy_condition: str, sell_condition: str) -> str:
            """Number of firms the unified BUY / SELL rule selects on the current decision date (fundamentals and
            trailing-30-day sentiment together, exactly as in training; no returns). Use it instead of combining the
            separate condition tools by hand."""
            for c in (buy_condition, sell_condition):
                if (e := _check(c, ALL_VARS)):
                    return e
            d = S["current_eval_date"]
            X = decision_frame(d)
            con = sqlite3.connect(":memory:")
            X.to_sql("x", con, index=False)
            n = pd.read_sql_query(f"SELECT SUM(CASE WHEN ({buy_condition}) THEN 1 ELSE 0 END) AS b, "
                                  f"SUM(CASE WHEN ({sell_condition}) THEN 1 ELSE 0 END) AS s, "
                                  f"SUM(CASE WHEN ({buy_condition}) AND ({sell_condition}) THEN 1 ELSE 0 END) AS both_ "
                                  f"FROM x", con).iloc[0]
            con.close()
            return (f"Decision date {d}: {len(X)} firms. BUY selects {int(n.b or 0)}, SELL selects {int(n.s or 0)}, "
                    f"selected by both: {int(n.both_ or 0)}.")

        T.update(overlay_search=overlay_search, count_unified_rule=count_unified_rule)

    gens = {"Fundamental Quant Developer": ns["fundamentals_generator"],
            "Alternative Data Quant Developer": ns["sentiment_generator"]}
    for a in gens.values():          # replace the revised backtest tool by the v2 one; add the combined tool
        a.tools = [T.get(t.name, t) for t in a.tools] + [backtest_combined_rule]
        if v3:
            a.tools = a.tools + [T["describe_variables"], T["threshold_grid"]]
    ns["reflector_agent"].tools = [backtest_combined_rule] + ([T["compare_integrations"], T["describe_variables"]] if v3 else [])
    if v5:
        ns["reflector_agent"].tools = ns["reflector_agent"].tools + [T["overlay_search"]]
        ns["sentiment_generator"].tools = ns["sentiment_generator"].tools + [T["overlay_search"]]
        ns["evaluation_agent"].tools = list(ns["evaluation_agent"].tools) + [T["count_unified_rule"]]
    ns["curator_agent"].tools = [backtest_combined_rule]

    Task, Crew, Process = ns["Task"], ns["Crew"], ns["Process"]
    QX, SX = ns["QUANT_EXPECTED_OUTPUT"], ns["SENTIMENT_EXPECTED_OUTPUT"]
    gf, gs, refl, cur = ns["fundamentals_generator"], ns["sentiment_generator"], ns["reflector_agent"], ns["curator_agent"]

    def history_text() -> str:
        if not S["ace_history"]:
            return "(none yet: this is round 1)"
        lines = []
        for h in S["ace_history"]:
            if h.get("error"):
                lines.append(f"Round {h['round']}: the curated unified rule could not be scored ({h['error']}). "
                             f"Write it as two lines 'BUY if: <condition>' and 'SELL if: <condition>'.")
            else:
                lines.append(f"Round {h['round']}: BUY if: {h['BUY']} | SELL if: {h['SELL']} -> objective "
                             f"{h['objective']:+.4f} per month (t {h['t']:+.2f}, positive in {h['positive_months']}/"
                             f"{h['months']} months; avg {h['avg_buy']:.1f} BUY / {h['avg_sell']:.1f} SELL names); "
                             f"Curator decision: {h['decision']}")
        best = max((h for h in S["ace_history"] if not h.get("error")), key=lambda h: h["objective"], default=None)
        if best:
            lines.append(f"Best so far: round {best['round']} ({best['objective']:+.4f}).")
        return "\n".join(lines)

    def reflector_guard(output):
        k = S["backtests"]["backtest_combined_rule"] - S["_refl_start"]
        S["_refl_tries"] += 1
        if v3 and S["backtests"]["compare_integrations"] - S["_cmp_start"] < 1 and S["_refl_tries"] <= 2:
            S["guardrail_log"].append({"role": "Strategy Reflector", "tool": "compare_integrations", "calls": 0, "accepted": False})
            return False, ("Rejected: call compare_integrations with the current fundamental and sentiment rules first, "
                           "and justify the AND/OR structure of the unified rule from its result.")
        if k >= reflector_tests or S["_refl_tries"] > 2:
            if k < reflector_tests:
                S["guardrail_log"].append({"role": "Strategy Reflector", "tool": "backtest_combined_rule", "calls": k,
                                           "accepted": "after retries"})
            return True, output
        S["guardrail_log"].append({"role": "Strategy Reflector", "tool": "backtest_combined_rule", "calls": k, "accepted": False})
        return False, (f"Rejected: you called backtest_combined_rule {k} time(s); at least {reflector_tests} are required "
                       f"(the current unified rule and at least one candidate change). Report the objective before and "
                       f"after each change you propose.")

    def converged() -> bool:
        obj = [h.get("objective", float("-inf")) for h in S["ace_history"]]
        return len(obj) > PATIENCE and max(obj[-PATIENCE:]) <= max(obj[:-PATIENCE]) + 1e-4

    def dist_text() -> str:
        return f"\nVARIABLE DISTRIBUTIONS (describe_variables output):\n{S['describe_text']}" if S["describe_text"] else ""

    def analyses_text(limit: int = 30) -> str:
        other = [(k, v) for k, v in S["tested"].items() if k[0] != "backtest_combined_rule"][-limit:]
        if not other:
            return ""
        return "\nANALYSES ALREADY RUN (identical repeats are refused; use these results):\n" + "\n".join(
            f"- {k[0]}({', '.join(x for x in k[1:] if x)}) -> {v['summary']}" for k, v in other)

    def ledger_text(limit: int = 25) -> str:
        done = [(k, v) for k, v in S["tested"].items() if k[0] == "backtest_combined_rule"]
        if not done:
            return analyses_text() if v5 else ""
        done = sorted(done, key=lambda kv: -kv[1]["objective"])[:limit]
        return "\nUNIFIED RULES ALREADY BACKTESTED (best first; do not repeat them):\n" + "\n".join(
            f"- BUY if: {k[1]} | SELL if: {k[2]} -> {v['objective']:+.4f}" for k, v in done) + (analyses_text() if v5 else "")

    def v4_problems(text: str, r: dict) -> list[str]:
        out = []
        dom = lambda c, vs: any(re.search(rf"\b{v}\b", c) for v in vs)
        for side in ("BUY", "SELL"):
            if not (dom(r[side], FUND_VARS) and dom(r[side], SENT_VARS)):
                out.append(f"{side} side does not use both a fundamental and a sentiment variable.")
        sc = score_rule(r["BUY"], r["SELL"], *S["window"])
        if sc.get("error"):
            return out + [sc["error"]]
        m = sc["table"]
        for side, col in (("BUY", "n_buy"), ("SELL", "n_sell")):
            if m[col].mean() < MIN_NAMES or (m[col] == 0).any():
                out.append(f"{side} side selects {m[col].mean():.1f} names per month on average and none in "
                           f"{int((m[col] == 0).sum())} month(s); need >= {MIN_NAMES} on average and >= 1 every month.")
        if v5 and (ns_ := null_sensitive(r["BUY"], r["SELL"], *S["window"])):
            out.append(f"{'/'.join(ns_)} selection depends on firms without news (avg_sentiment is NULL for them): wrap "
                       f"every avg_sentiment condition in a group with news_count >= 1, e.g. '(news_count >= 1 AND "
                       f"avg_sentiment > X)' or 'NOT (news_count >= 1 AND avg_sentiment < X)'.")
        bad = [x for side in ("BUY", "SELL") for x in numbers(r[side]) if not traced(x, S["seen_numbers"])]
        if bad:
            out.append(f"numbers {sorted(set(bad))} are not values printed by describe_variables or threshold_grid; "
                       f"use percentile cutoffs from those tools.")
        sec4 = re.split(r"\n\s*(?:#+\s*)?\**\s*4\.", text, maxsplit=1)
        o = sc["objective"]
        quoted = sec4[1:] and any(abs(x - o) <= 6e-5 or abs(x / 100 - o) <= 6e-5 for x in numbers(sec4[1]))
        if not quoted:
            out.append(f"section 4 does not quote the final rule's in-window LONG-SHORT objective ({o:+.4f}).")
        if not re.search(r"PROVENANCE", text, re.I):
            out.append("section 5 THRESHOLD PROVENANCE is missing.")
        return out

    def curator_guard(output):
        S["_cur_tries"] += 1
        r = extract_unified(str(output))
        if not r["BUY"] or not r["SELL"]:
            ok, msg = False, "Rejected: section 3 must contain the lines '- BUY if: <condition>' and '- SELL if: <condition>'."
        else:
            ok = ("backtest_combined_rule", _norm(r["BUY"]), _norm(r["SELL"])) in S["tested"]
            msg = ("Rejected: the unified rule you wrote has not been backtested exactly as written. Backtest it with "
                   "backtest_combined_rule (or adopt a rule that was backtested) and report its objective.")
            if v4:
                probs = ([] if ok else ["the unified rule has not been backtested exactly as written (backtest it with "
                                        "backtest_combined_rule, or adopt a rule that was backtested)."]) + v4_problems(str(output), r)
                ok = not probs
                msg = "Rejected. Fix ALL of these and resubmit the full rulebook:\n- " + "\n- ".join(probs)
        if ok or S["_cur_tries"] > (3 if v4 else 2):
            if not ok:
                S["guardrail_log"].append({"role": "Rulebook Curator", "check": "final rule backtested", "accepted": "after retries"})
            return True, output
        S["guardrail_log"].append({"role": "Rulebook Curator", "check": "final rule backtested", "accepted": False})
        return False, msg

    def run_ace_loop(training_start, training_end, iterations=None):
        S["window"] = (training_start, training_end)
        rulebook = """BASE RULEBOOK v1.0:
[FUNDAMENTALS]: Find z-score combinations for value, momentum, and size between -2.0 and 2.0.
[SENTIMENT]: Identify actionable combinations of trailing 30-day sentiment score averages and news volume.
[INTEGRATION]: Formulate a SINGLE cross-domain boolean equation using AND/OR logic that contains both fundamental and sentiment variables in the same rule. NO point scoring."""
        for i in range(1, max_rounds + 1):
            print(f"\n--- ACE Iteration {i} (v2) ---")
            common = (f"\n{OBJECTIVE_NOTE}\n{SIGN_NOTE}\nAll data tools only show the training window "
                      f"{training_start} .. {training_end}.\nSCORE HISTORY OF THE UNIFIED RULE:\n{history_text()}"
                      + (V3_NOTE + ledger_text() if v3 else "") + (V4_NOTE + (V5_NOTE if v5 else "") + dist_text() if v4 else "")
                      + f"\nCURRENT RULEBOOK:\n{rulebook}")
            if v4 and S["describe_text"]:        # explore_once: the distributions are now in every description
                for a in (gf, gs, refl):
                    a.tools = [t for t in a.tools if t.name != "describe_variables"]
            fund_task = Task(description=f"Round {i}. Generate fundamental rules for {training_start} to {training_end}. "
                                         f"Test hypotheses against 'ret_fwd_1'." + common,
                             expected_output=QX, agent=gf)
            sent_task = Task(description=f"Round {i}. Generate sentiment rules for {training_start} to {training_end}. "
                                         f"Test hypotheses against 'ret_fwd_1'." + common,
                             expected_output=SX, agent=gs)
            S["_refl_start"], S["_refl_tries"] = S["backtests"]["backtest_combined_rule"], 0
            S["_cmp_start"], S["round"], S["_cur_tries"] = S["backtests"]["compare_integrations"], i, 0
            reflect_task = Task(
                description=("Analyze BOTH the fundamental and sentiment execution logs. Your goal is to raise the "
                             "objective of the UNIFIED rule. First backtest the current unified rule with "
                             "backtest_combined_rule, then backtest each candidate change (including how the fundamental "
                             "and sentiment parts are combined: AND vs OR). Propose only changes that raised the "
                             "LONG-SHORT objective in your own backtests, and report the objective before and after "
                             "each. Output targeted 'delta' updates." + common),
                expected_output="Structured list of delta updates for Fundamentals, Sentiment, and Signal Integration, "
                                "each with the backtested objective before and after.",
                agent=refl, context=[fund_task, sent_task], guardrail=reflector_guard, guardrail_max_retries=3)
            curate_task = Task(
                description=(f"Round {i} of at most {max_rounds}. Integrate the Reflector's delta updates into the master "
                             f"rulebook. Keep a delta only if its backtest raised the LONG-SHORT objective; if the score "
                             f"history shows an earlier rule scored higher, you may revert to it. You may verify the "
                             f"final unified rule with backtest_combined_rule." + common +
                             "\n\nOUTPUT REQUIREMENTS: write section 3 exactly as\n3. UNIFIED BOOLEAN INTEGRATION RULE\n"
                             "- BUY if: <condition>\n- SELL if: <condition>\n"
                             + ("then 4. ECONOMIC RATIONALE (quoting the final rule's in-window objective, t, names per "
                                "side, and the compare_integrations row that chose the structure) and 5. THRESHOLD "
                                "PROVENANCE (each threshold -> tool and row), " if v4 else "")
                             + "and end with exactly one line "
                             f"'DECISION: CONTINUE' or 'DECISION: STOP'. Choose STOP when further rounds are unlikely to "
                             f"raise the objective. STOP takes effect from round {min_rounds}; round {max_rounds} is the last."),
                expected_output="The updated master rulebook (fundamental rules, sentiment rules, unified rule in section "
                                "3, rationale), ending with DECISION: CONTINUE or DECISION: STOP.",
                agent=cur, context=[reflect_task], **({"guardrail": curator_guard, "guardrail_max_retries": 4 if v4 else 3} if v3 else {}))
            crew = Crew(agents=[gf, gs, refl, cur], tasks=[fund_task, sent_task, reflect_task, curate_task],
                        process=Process.sequential, verbose=False)
            rulebook = str(crew.kickoff())
            r, dec = extract_unified(rulebook), decision(rulebook)
            h = {"round": i, "BUY": r["BUY"], "SELL": r["SELL"], "decision": dec}
            if not r["BUY"] or not r["SELL"]:
                h["error"] = "no 'BUY if:' / 'SELL if:' line found in section 3"
            else:
                sc = score_rule(r["BUY"], r["SELL"], training_start, training_end)
                h.update({k: v for k, v in sc.items() if k != "table"})
                if v4 and not sc.get("error"):
                    h["v4_problems"] = v4_problems(rulebook, r)
            S["ace_history"].append(h)
            print(f"    round {i}: objective {h.get('objective')} decision {dec}")
            if v3:
                S.setdefault("rulebooks", {})[i] = rulebook
            if i >= min_rounds and dec == "STOP":
                break
            if v4 and i >= min_rounds and converged():       # convergence: no gain over the last PATIENCE rounds
                S["stopped_by"] = f"converged (no improvement in {PATIENCE} rounds)"
                print(f"    {S['stopped_by']}")
                break
        if v3:                           # keep the best-scoring curated rulebook (as announced to the agents)
            ok = [h for h in S["ace_history"] if not h.get("error")]
            if v4 and any(not h.get("v4_problems") for h in ok):
                ok = [h for h in ok if not h.get("v4_problems")]
            if ok:
                best = max(ok, key=lambda h: h["objective"])
                last = S["ace_history"][-1]
                if last.get("error") or best["objective"] > last["objective"] + 1e-12 or best is not last and last not in ok:
                    S["reverted_to_round"] = best["round"]
                    print(f"    final rulebook reverted to round {best['round']} ({best['objective']:+.4f})")
                    return S["rulebooks"][best["round"]]
        return rulebook

    ns["run_ace_loop"] = run_ace_loop
    ns["_checks"] = {"curator_guard": curator_guard, **({"v4_problems": v4_problems} if v4 else {})}   # for tests

    if v4:
        ev, IX = ns["evaluation_agent"], ns["INTEGRATED_EXPECTED_OUTPUT"]

        def generate_zero_shot_signals(rulebook, eval_date):
            r = extract_unified(rulebook)
            tries = {"n": 0}

            def fidelity_guard(output):
                tries["n"] += 1
                o = extract_unified(str(output))
                ok = _norm(o["BUY"]) == _norm(r["BUY"]) and _norm(o["SELL"]) == _norm(r["SELL"])
                S["guardrail_log"].append({"role": "Final Strategy Evaluator", "check": "rule reproduced verbatim",
                                           "accepted": ok or "after retries" if (ok or tries["n"] > 2) else False})
                if ok or tries["n"] > 2:
                    return True, output
                return False, ("Rejected: section 3 must reproduce the rulebook's unified rule VERBATIM:\n"
                               f"- BUY if: {r['BUY']}\n- SELL if: {r['SELL']}\nDo not add, drop or change any condition.")
            t = Task(description=f"""Apply this optimized rulebook to datadate = '{eval_date}' WITHOUT CHANGING IT.
        1. Section 3 of your output must be exactly the rulebook's unified rule:
           - BUY if: {r['BUY']}
           - SELL if: {r['SELL']}
        2. {"Call count_unified_rule once with exactly these two conditions and report its counts" if v5 else
            "Use the condition testing tools only to report how many firms each side selects on " + eval_date}
           (forward returns are blocked); do not modify thresholds or add conditions.
        3. Copy sections 1, 2, 4 and 5 (rationale and threshold provenance) from the rulebook, and add one line with the
           number of BUY and SELL names on {eval_date}.

        OPTIMIZED RULEBOOK:
        {rulebook}
        """, expected_output=IX + "\nSection 3 must reproduce the rulebook's unified rule verbatim; then sections 4 and 5 from the rulebook.",
                     agent=ev, guardrail=fidelity_guard, guardrail_max_retries=3)
            return Crew(agents=[ev], tasks=[t], process=Process.sequential, verbose=False).kickoff()

        ns["generate_zero_shot_signals"] = generate_zero_shot_signals
    return ns
