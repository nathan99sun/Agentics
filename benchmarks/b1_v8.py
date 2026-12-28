"""Benchmark (1), v8 arm: v7 (JSON rulebook, operator check, fundamentals-only baseline) plus fixes for the items the
v7 judge still scored 1 (2026-12-18):

  parsimony        replaces v7's argmax: a side may use sentiment only if its operator beats the simpler one (F_ONLY /
                   S_ONLY) by at least MAT per month; otherwise the simpler operator is required
  sentiment_split  tool: among the names fundamentals select on a side, the edge above / below each sentiment cutoff
                   (and for min_news 1 / 3), i.e. where sentiment actually separates winners from losers
  describe_selection tool: what the selected names look like (size / value / momentum / news-coverage percentiles versus
                   the universe, overlap with the size and momentum extremes, month-by-month edge): material for a
                   mechanism
  no_reexplore     from round 2 the exploration results are part of every task description; explore_variable is refused
                   for variables already explored, and a ledger lists the rulebooks already evaluated
  search_agenda    from round 2 the code lists untested directions (unexplored variables, neighbouring cutoffs, extra
                   atoms, operators and min_news values not yet tried)
  disjoint         BUY and SELL may not select the same name in any training month
  explored_atoms   every atom's variable must have been explored (explore_variable / sentiment_split)
  leg_rationale    the rationale has one entry per atom ("legs": leg, mechanism, evidence, textbook_sign, risk); quoted
                   numbers must come from tool outputs; "significant" only with |t| >= 2

v8.1 (after the v8 pilot judge, same day):
  best_valid       every evaluated rulebook is recorded with whether it is acceptable as final; the Curator may not
                   finish more than BEST_GAP below the best acceptable rulebook already evaluated (shown in the ledger)
  operator_variant evaluate_rulebook also evaluates the same atoms with the best valid operator on each side, so the
                   stronger integration is a concrete, evaluated candidate (not just a row of a table)
  atom_edges       evaluate_rulebook prints each used atom's edge on its own; each legs entry must quote its own atom's
                   edge (not the whole side's)
  textbook_check   the code knows the textbook sign of each atom (TEXTBOOK) and rejects a textbook_sign that claims the
                   opposite; legs for atoms the rule does not use are rejected
  error_hints      schema errors (F_VETO / S_VETO without the other side's atoms, ...) say how to fix them
"""
from __future__ import annotations

import ast
import copy
import json
import re

import numpy as np
import pandas as pd

from .b1_ace_pipeline import MODEL
from .b1_revised import FUND_VARS, SENT_VARS
from .b1_v2 import MIN_NAMES, OBJECTIVE_NOTE, PATIENCE, SIGN_NOTE, apply_rule, decision, monthly, panel, v2_namespace
from .b1_v6 import (OP_TOL, OPS, SCHEMA_NOTE, V7_FIXES, RuleError, _atom_sql, _t, eval_text, evaluate, normalize,
                    percentiles, problems, render, rule_key, side_stats)

V8_FIXES = (*V7_FIXES, "parsimony", "sentiment_split", "describe_selection", "no_reexplore", "search_agenda",
            "disjoint", "explored_atoms", "leg_rationale", "one_operator_rule", "textbook_facts", "delta_verdicts",
            "best_valid", "operator_variant", "atom_edges", "textbook_check", "error_hints")
# the textbook long-run sign of each variable: +1 = HIGH values earn more, -1 = LOW values earn more
TEXTBOOK = {"mve": -1, "bm": +1, "mom12m": +1, "avg_sentiment": +1}
AGAINST_WORDS = ("opposite", "against", "contrary", "inconsistent", "contradict", "reverse", "not consistent")
BEST_GAP = 0.003         # best_valid: a valid evaluated rulebook this much better than the final must be adopted


def error_hint(e: Exception) -> str:
    """error_hints: say how to fix the schema errors agents kept repeating."""
    m = str(e)
    if "F_VETO on" in m:
        return (m + ". F_VETO on a side removes the names the OTHER side's sentiment selects, so it needs sentiment atoms "
                "on the other side. Fix: add sentiment atoms to that other side, or use F_ONLY / AND instead.")
    if "S_VETO on" in m:
        return (m + ". S_VETO on a side removes the names the OTHER side's fundamentals select, so it needs fundamental "
                "atoms on the other side. Fix: add them, or use S_ONLY / AND instead.")
    if "needs sentiment" in m or "needs fundamental" in m:
        return m + ". Fix: add the missing atoms on that side, or switch to an operator that does not need them."
    return m
MAT = 0.002              # parsimony: minimum gain per month for sentiment to enter a side
COMPLEXITY = {"F_ONLY": 0, "S_ONLY": 0, "F_VETO": 1, "S_VETO": 1, "AND": 2, "OR": 2}
LEGS_NOTE = """RATIONALE FORMAT (v8): besides "rationale" (a short summary), the JSON has "legs": one entry per atom of the
final rulebook, e.g. {"leg": "BUY <variable> > p<percentile>", "mechanism": "...", "evidence": "...", "textbook_sign": "...", "risk": "..."}.
- mechanism: the economic channel (risk premium, behavioural under/over-reaction, flows or market regime) that makes this
  condition earn its edge, supported by describe_selection (what the selected names look like) for this window.
- evidence: THIS atom's own numbers from the ATOMS ON THEIR OWN table of evaluate_rulebook (edge, t, names), plus
  any side-level numbers, copied exactly from tool outputs. Only describe atoms the final rule uses.
- textbook_sign: whether the window's evidence has the sign the literature expects (e.g. the classic small-cap premium)
  or the opposite, and what that implies (regime bet, momentum proxy, ...).
- risk: the main way this leg can fail out of sample.
Call something "significant" only if its |t| >= 2; otherwise say "weak" or "not significant".
TEXTBOOK SIGNS (the literature's long-run evidence, to compare with this window):
- size (mve): SMALL caps earn more than large caps (the size premium); buying large / shorting small is the OPPOSITE
  sign, i.e. a bet that the large-cap leadership of the window persists.
- value (bm): HIGH book-to-market (cheap) stocks earn more than low (growth) stocks (the value premium).
- momentum (mom12m): past 12-month WINNERS keep outperforming losers over the next months (momentum).
- news sentiment (avg_sentiment): positive news predicts short-term outperformance (slow diffusion of news), negative
  news underperformance; the effect is strongest for names with more coverage."""


def lenient_json(text):
    """JSON from an agent's tool argument: tolerate code fences, single quotes, Python literals and trailing junk.
    Raises ValueError with the parse error, so the agent can see what to fix."""
    if not isinstance(text, str):
        return text
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError as e:
        err = e
    try:
        obj, end = json.JSONDecoder().raw_decode(t)            # valid JSON followed by junk such as a stray ']}'
        return obj
    except Exception:
        pass
    try:
        return ast.literal_eval(t)
    except Exception:
        pass
    raise ValueError(f"invalid JSON ({err.msg} at character {err.pos}: ...{t[max(0, err.pos - 30):err.pos + 30]}...)")


def tried_sets(S) -> dict:
    """What has been evaluated so far: atoms (side, var, op, pct), operators per side, min_news values."""
    out = {"atoms": set(), "ops": {"buy": set(), "sell": set()}, "min_news": set()}
    for k in S["tested"]:
        if k[0] != "eval":
            continue
        rb = json.loads(k[1])
        for d in ("fundamental", "sentiment"):
            for side in ("buy", "sell"):
                for a in rb[d][side]:
                    out["atoms"].add((side, a["var"], a["op"], a["pct"]))
        for side in ("buy", "sell"):
            out["ops"][side].add(rb["integration"][side])
        out["min_news"].add(rb["sentiment"]["min_news"])
    return out


def v8_namespace(model: str = MODEL, calls_per_minute: int = 60, min_tests: int = 3, min_rounds: int = 3,
                 max_rounds: int = 10, single_generator: bool = False) -> dict:
    """single_generator (ablation): one Signal Generator with both domains' tools and data notes replaces the
    Fundamentals and Sentiment generators; it must evaluate as many candidates as the two did together (2 + 2)."""
    v7 = True
    ns = v2_namespace(model, calls_per_minute, min_tests, min_rounds, max_rounds, v5=True)
    from crewai import Crew, Process, Task                 # the plain Task: v6 sets its own guardrails
    tool, rate_limit, S = ns["tool"], ns["rate_limit"], ns["PIPELINE_STATE"]
    S.update(fixes=list(V8_FIXES), cache={}, rb=None, Q=None, rulebooks={}, evals=0, explored=set(), seen_nums=set())
    S["backtests"].update(evaluate_rulebook=0, try_deltas=0, explore_variable=0, sentiment_split=0, describe_selection=0)

    def _rec(out: str) -> str:            # numbers the agents may quote: everything a tool printed
        S["seen_nums"].update(float(x) for x in re.findall(r"[-+]?\d*\.\d+|\d+", out))
        return out

    def _blocked():
        return None if S["allow_returns"] else "SECURITY BLOCK: forward returns are not available during zero-shot evaluation."

    def _overlap(rb: dict, ev: dict) -> int:
        import sqlite3
        P = panel(*S["window"])
        con = sqlite3.connect(":memory:")
        P.to_sql("x", con, index=False)
        c = ev["compiled"]
        n = pd.read_sql_query(f"SELECT SUM(CASE WHEN ({c['BUY'] or '0'}) AND ({c['SELL'] or '0'}) THEN 1 ELSE 0 END) AS n "
                              f"FROM x", con).n.iloc[0]
        con.close()
        return int(n or 0)

    def _record(rb: dict, ev: dict) -> bool:
        """best_valid: remember every evaluated rulebook, its objective and whether it is acceptable as final."""
        ok = not problems(rb, ev) and _overlap(rb, ev) == 0
        S["tested"][("eval", rule_key(rb))] = {"round": S.get("round"), "objective": ev["objective"], "ok": ok,
                                                "summary": f"objective {ev['objective']:+.4f}"}
        return ok

    def atom_stats(rb: dict) -> list[dict]:
        """atom_edges: each used atom on its own, on its side (sentiment atoms with the rulebook's min_news)."""
        P, rows = panel(*S["window"]), []
        for side, a in used_atoms(rb):
            expr = _atom_sql(a, S["Q"])
            if a["var"] == "avg_sentiment":
                expr = f"(news_count >= {rb['sentiment']['min_news']} AND {expr})"
            st = side_stats(P, expr, side)
            if st:
                rows.append({"side": side.upper(), "atom": f"{a['var']} {a['op']} p{a['pct']}", "var": a["var"],
                             "op": a["op"], "edge": round(st["edge"], 4), "t": round(st["t"], 2),
                             "avg_names": round(st["avg_names"], 1)})
        return rows

    def atom_text(rb: dict) -> str:
        rows = atom_stats(rb)
        if not rows:
            return ""
        T = pd.DataFrame(rows).drop(columns=["var", "op"])
        return ("ATOMS ON THEIR OWN (each used atom alone on its side; quote THESE numbers in that atom's legs entry):\n"
                + T.to_string(index=False))

    @tool("explore_variable")
    @rate_limit
    def explore_variable(variable: str) -> str:
        """Distribution of one variable over the training window and its edge at each percentile cutoff: BUY = above
        the p-th percentile, SELL = below the (100-p)-th percentile. Use it to choose atoms ({var, op, pct}).
        Variables: mve, bm, mom12m, avg_sentiment (among firms with news; also shows how many firms have news)."""
        if (b := _blocked()):
            return b
        if variable not in (*FUND_VARS, "avg_sentiment"):
            return f"Error: variable must be one of {[*FUND_VARS, 'avg_sentiment']}."
        key = ("explore", variable)
        if key in S["cache"]:
            return (f"REFUSED: {variable} was already explored; its result is in your task description under "
                    "EXPLORATION RESULTS. Do not explore it again.")
        start, end = S["window"]
        P = panel(start, end)
        Q = S["Q"]
        news = P.news_count >= 1
        rows = []
        for p in (50, 60, 70, 80, 90, 95):
            hi, lo = Q[variable][p], Q[variable][100 - p]
            g = (lambda e: f"news_count >= 1 AND {e}") if variable == "avg_sentiment" else (lambda e: e)
            m = monthly(apply_rule(P, g(f"{variable} > {hi}"), g(f"{variable} < {lo}")))
            rows.append({"BUY atom": f"> p{p} ({hi})", "BUY edge": round(m.buy_edge.mean(), 4), "t_buy": round(_t(m.buy_edge), 2),
                         "BUY names": round(m.n_buy.mean(), 1), "SELL atom": f"< p{100 - p} ({lo})",
                         "SELL edge": round(m.sell_short_edge.mean(), 4), "t_sell": round(_t(m.sell_short_edge), 2),
                         "SELL names": round(m.n_sell.mean(), 1)})
        pct = "  ".join(f"p{p}={Q[variable][p]}" for p in (5, 10, 20, 30, 50, 70, 80, 90, 95))
        extra = ""
        if variable == "avg_sentiment":
            nc = P.groupby("datadate").news_count.apply(lambda x: pd.Series({k: int((x >= k).sum()) for k in (1, 3, 5, 10)}))
            extra = ("\nFirms per month-end with at least k news items (trailing 30 days): "
                     + ", ".join(f"k={k}: {v:.0f}" for k, v in nc.groupby(level=1).mean().items()))
        out = (f"{variable}, training window {start} .. {end} ({P.datadate.nunique()} month-ends, ~{len(P) / P.datadate.nunique():.0f} "
               f"firms each).\nPercentiles: {pct}{extra}\nEdges (positive = good; SELL edge = what shorting earned):\n"
               + pd.DataFrame(rows).to_string(index=False))
        S["cache"][key] = out
        S["backtests"]["explore_variable"] += 1
        S["explored"].add(variable)
        return _rec(out)

    @tool("evaluate_rulebook")
    @rate_limit
    def evaluate_rulebook(rulebook_json: str) -> str:
        """Evaluate a rulebook JSON (see RULEBOOK JSON SCHEMA) over the training window: the compiled rule, the
        OBJECTIVE (mean monthly LONG-SHORT), names per side, the edge of every integration operator on each side, and
        the INTERACTION tables (how the names fundamentals select perform when sentiment agrees / disagrees / is
        neutral / is missing). Identical rulebooks return the cached result."""
        if (b := _blocked()):
            return b
        try:
            rb = normalize(rulebook_json)
        except (RuleError, ValueError, TypeError) as e:
            return f"Error in rulebook JSON: {error_hint(e)}\n{SCHEMA_NOTE}"
        key = ("eval", rule_key(rb))
        if key in S["cache"]:
            return "ALREADY EVALUATED (identical result as before):\n" + S["cache"][key]
        start, end = S["window"]
        ev = evaluate(rb, start, end, S["Q"])
        out = eval_text(rb, ev, S["Q"])
        _record(rb, ev)
        out += "\n\n" + atom_text(rb)
        # operator_variant: the same atoms with the best valid operator on each side, evaluated
        O, var = ev["operators"], copy.deepcopy(rb)
        for side in ("buy", "sell"):
            V = O[(O.side == side.upper()) & (O.avg_names >= MIN_NAMES) & (O.min_names >= 1)]
            if len(V):
                var["integration"][side] = V.loc[V.edge.idxmax()].operator
        if var["integration"] != rb["integration"]:
            try:
                var = normalize(var)
                ev2 = evaluate(var, start, end, S["Q"], full=False)
                ok = _record(var, ev2)
                out += (f"\n\nBEST-OPERATOR VARIANT of these atoms (now evaluated): integration {json.dumps(var['integration'])}: "
                        f"objective {ev2['objective']:+.4f} (t {ev2['t']:+.2f}), names BUY {ev2['avg_buy']:.1f} / SELL "
                        f"{ev2['avg_sell']:.1f}; acceptable as final: {'yes' if ok else 'no'}.")
            except (RuleError, ValueError, TypeError):
                pass
        S["cache"][key] = out
        S["backtests"]["evaluate_rulebook"] += 1
        return _rec(out)

    @tool("try_deltas")
    @rate_limit
    def try_deltas(deltas_json: str) -> str:
        """Test delta updates to the CURRENT master rulebook, each on its own and all together. deltas_json is a JSON
        list of {"path": "...", "value": ...}; path is one of fundamental.buy, fundamental.sell, sentiment.buy,
        sentiment.sell, sentiment.min_news, integration.buy, integration.sell. Reports the objective before and after."""
        if (b := _blocked()):
            return b
        try:
            deltas = lenient_json(deltas_json)
            if isinstance(deltas, dict):
                deltas = [deltas]
            assert isinstance(deltas, list) and deltas
        except Exception as e:
            return (f'Error: {e}. deltas_json must be a JSON list like [{{"path": "integration.buy", "value": "F_VETO"}}]; '
                    "fix the JSON and call again.")
        base = S["rb"]
        if base is None:
            return "Error: there is no master rulebook yet (round 1): use evaluate_rulebook on complete candidate rulebooks."
        start, end = S["window"]
        b_ev = evaluate(base, start, end, S["Q"], full=False)
        rows, all_rb = [], copy.deepcopy(base)

        def apply(rb, d):
            path = str(d.get("path", ""))
            a, _, k = path.partition(".")
            if a not in ("fundamental", "sentiment", "integration") or not k:
                raise RuleError(f"bad path {path!r}")
            rb = copy.deepcopy(rb)
            rb[a][k] = d.get("value")
            return normalize(rb)
        for d in deltas[:12]:
            try:
                rb1 = apply(base, d)
                all_rb = apply(all_rb, d)
                ev = evaluate(rb1, start, end, S["Q"], full=False)
                pr = problems(rb1, ev)
                rows.append({"delta": f"{d.get('path')} = {json.dumps(d.get('value'))}", "objective": round(ev["objective"], 4),
                             "change": round(ev["objective"] - b_ev["objective"], 4), "t": round(ev["t"], 2),
                             "BUY/SELL names": f"{ev['avg_buy']:.1f}/{ev['avg_sell']:.1f}", "ok as final": "no" if pr else "yes",
                             "verdict": "KEEP" if ev["objective"] > b_ev["objective"] + 1e-4 and not pr else "DROP"})
                _record(rb1, ev)
            except (RuleError, ValueError, TypeError) as e:
                rows.append({"delta": str(d)[:80], "objective": None, "change": None, "t": None, "BUY/SELL names": "",
                             "ok as final": f"invalid: {error_hint(e)}"})
        try:
            ev = evaluate(all_rb, start, end, S["Q"], full=False)
            _record(all_rb, ev)
            together = (f"All valid deltas together: objective {ev['objective']:+.4f} (change "
                        f"{ev['objective'] - b_ev['objective']:+.4f}); BUY/SELL names {ev['avg_buy']:.1f}/{ev['avg_sell']:.1f}.")
        except Exception as e:
            together = f"All deltas together: invalid ({e})."
        S["backtests"]["try_deltas"] += 1
        return _rec(f"Current master rulebook objective: {b_ev['objective']:+.4f}.\n" + pd.DataFrame(rows).to_string(index=False)
                    + "\n" + together)

    def _rb_arg(rulebook_json):
        rb = lenient_json(rulebook_json) if isinstance(rulebook_json, str) else rulebook_json
        return normalize(rb)

    @tool("sentiment_split")
    @rate_limit
    def sentiment_split(rulebook_json: str, side: str) -> str:
        """Where does sentiment separate winners from losers AMONG THE NAMES FUNDAMENTALS SELECT on one side ("buy" or
        "sell")? For min_news 1 and 3 and each avg_sentiment percentile cutoff, it reports the edge of the fundamental
        names whose sentiment is above vs below the cutoff (and those without news), with names and t-statistics, and
        the edge a FILTER (keep the side's favourable part) or VETO (drop the unfavourable part) would give. Uses the
        fundamental part of the given rulebook JSON."""
        if (b := _blocked()):
            return b
        side = str(side).lower().strip()
        if side not in ("buy", "sell"):
            return 'Error: side must be "buy" or "sell".'
        try:
            rb = _rb_arg(rulebook_json)
        except (RuleError, ValueError, TypeError) as e:
            return f"Error in rulebook JSON: {e}"
        if not rb["fundamental"][side]:
            return f"Error: fundamental.{side} is empty."
        key = ("split", side, json.dumps(rb["fundamental"][side], sort_keys=True))
        if key in S["cache"]:
            return "REFUSED: this split was already run; its result is above in your context. Use it."
        import sqlite3
        start, end = S["window"]
        P, Q = panel(start, end), S["Q"]
        F = "(" + " AND ".join(f"{a['var']} {a['op']} {Q[a['var']][a['pct']]}" for a in rb["fundamental"][side]) + ")"
        con = sqlite3.connect(":memory:")
        P.to_sql("x", con, index=False)
        X = pd.read_sql_query(f"SELECT datadate, ret_fwd_1, avg_sentiment, news_count, CASE WHEN {F} THEN 1 ELSE 0 END AS f FROM x", con)
        con.close()
        X["edge"] = (X.ret_fwd_1 - X.groupby("datadate").ret_fwd_1.transform("mean")) * (1 if side == "buy" else -1)
        X = X[X.f == 1]
        nm = X.datadate.nunique()

        def stat(mask):
            G = X[mask].groupby("datadate").edge.mean()
            return round(G.mean(), 4) if len(G) else np.nan, round(_t(G), 2), round(mask.sum() / nm, 1)
        fav = ">" if side == "buy" else "<"            # sentiment that agrees with the side
        rows = []
        base = stat(X.f == 1)
        for mn in (1, 3):
            news = X.news_count >= mn
            for p in (10, 20, 30, 50, 70, 80, 90):
                c = Q["avg_sentiment"][p]
                hi, lo = news & (X.avg_sentiment > c), news & (X.avg_sentiment < c)
                agree, disagree = (hi, lo) if side == "buy" else (lo, hi)
                e_a, t_a, n_a = stat(agree)
                e_d, t_d, n_d = stat(disagree)
                rows.append({"min_news": mn, "cutoff": f"p{p} ({c})", "agree_edge": e_a, "agree_t": t_a, "agree_names": n_a,
                             "disagree_edge": e_d, "disagree_t": t_d, "disagree_names": n_d,
                             "FILTER_edge": stat(agree)[0], "VETO_edge": stat(~disagree)[0]})
        e0, t0, n0 = stat(X.news_count == 0)
        out = (f"Sentiment split of fundamental.{side} = {F} ({start} .. {end}). All fundamental names: edge {base[0]:+.4f} "
               f"(t {base[1]:+.2f}, {base[2]} names/month); without news: edge {e0} (t {t0}, {n0} names). 'agree' = "
               f"avg_sentiment {fav} cutoff (favourable for {side.upper()}). FILTER keeps the agreeing names; VETO drops the "
               f"disagreeing names (and keeps names without news). In the JSON, FILTER = AND with sentiment.{side}; VETO = "
               f"F_VETO with sentiment.{'sell' if side == 'buy' else 'buy'}.\n" + pd.DataFrame(rows).to_string(index=False))
        S["cache"][key] = out
        S["explored"].add("avg_sentiment")
        S["backtests"]["sentiment_split"] += 1
        return _rec(out)

    @tool("describe_selection")
    @rate_limit
    def describe_selection(rulebook_json: str, side: str) -> str:
        """What the names a rulebook selects on one side ("buy" or "sell") look like over the training window: their
        average percentile rank (0-100, within each month) of mve (size), bm (value), mom12m (momentum), news coverage
        and sentiment versus the universe, the share that are also in the size / momentum top or bottom quintile, and the
        side's month-by-month edge. Use it to explain the economic mechanism of each leg."""
        if (b := _blocked()):
            return b
        side = str(side).lower().strip()
        if side not in ("buy", "sell"):
            return 'Error: side must be "buy" or "sell".'
        try:
            rb = _rb_arg(rulebook_json)
        except (RuleError, ValueError, TypeError) as e:
            return f"Error in rulebook JSON: {e}"
        key = ("describe", side, rule_key(rb))
        if key in S["cache"]:
            return "REFUSED: already described; the result is above in your context."
        import sqlite3
        from .b1_v6 import compile_rule
        start, end = S["window"]
        P = panel(start, end).copy()
        expr = compile_rule(rb, S["Q"])[side.upper()]
        con = sqlite3.connect(":memory:")
        P.to_sql("x", con, index=False)
        sel = pd.read_sql_query(f"SELECT CASE WHEN {expr} THEN 1 ELSE 0 END AS s FROM x", con).s.values == 1
        con.close()
        for v in ("mve", "bm", "mom12m", "news_count"):
            P[f"r_{v}"] = P.groupby("datadate")[v].rank(pct=True) * 100
        P["r_avg_sentiment"] = P[P.news_count >= 1].groupby("datadate").avg_sentiment.rank(pct=True) * 100
        S_ = P[sel]
        prof = pd.DataFrame({"selected (avg pct rank)": [round(S_[f"r_{v}"].mean(), 1) for v in ("mve", "bm", "mom12m", "news_count", "avg_sentiment")],
                             "universe": [50.0] * 5}, index=["size mve", "value bm", "momentum mom12m", "news coverage", "sentiment (news firms)"])
        share = {"top size quintile": (S_.r_mve > 80).mean(), "bottom size quintile": (S_.r_mve <= 20).mean(),
                 "top momentum quintile": (S_.r_mom12m > 80).mean(), "bottom momentum quintile": (S_.r_mom12m <= 20).mean(),
                 "with news": (S_.news_count >= 1).mean()}
        m = monthly(apply_rule(P.drop(columns=[c for c in P if c.startswith("r_")]), expr if side == "buy" else "0", expr if side == "sell" else "0"))
        e = m.buy_edge if side == "buy" else m.sell_short_edge
        out = (f"Selection profile, {side.upper()} side ({start} .. {end}), {len(S_) / P.datadate.nunique():.1f} names per month.\n"
               + prof.to_string() + "\nShares: " + ", ".join(f"{k} {v:.0%}" for k, v in share.items())
               + f"\nMonthly edge (next-month, positive = good): " + ", ".join(f"{d[:7]} {x:+.4f}" for d, x in zip(m.month_end, e))
               + f"\nMean {e.mean():+.4f}, t {_t(e):+.2f}, positive in {int((e > 0).sum())}/{len(e)} months.")
        S["cache"][key] = out
        S["backtests"]["describe_selection"] += 1
        return _rec(out)

    T = {"explore_variable": explore_variable, "evaluate_rulebook": evaluate_rulebook, "try_deltas": try_deltas,
         "sentiment_split": sentiment_split, "describe_selection": describe_selection}
    schema_tools = [t for t in ns["fundamentals_generator"].tools if t.name == "get_database_schema"] + \
                   [t for t in ns["sentiment_generator"].tools if t.name == "get_sentiment_schema"]
    gf, gs, refl, cur = ns["fundamentals_generator"], ns["sentiment_generator"], ns["reflector_agent"], ns["curator_agent"]
    gf.tools = schema_tools[:1] + [explore_variable, evaluate_rulebook]
    gs.tools = schema_tools[1:] + [explore_variable, evaluate_rulebook, sentiment_split]
    refl.tools = [evaluate_rulebook, try_deltas, sentiment_split]
    cur.tools = [evaluate_rulebook, describe_selection]
    for a in (gf, gs, refl, cur):
        a.backstory = a.backstory + "\n\n" + SIGN_NOTE
    if single_generator:
        gf.role = "Quant Developer (fundamentals and news sentiment)"
        gf.goal = ("Develop the whole rulebook: fundamental atoms (mve, bm, mom12m), sentiment atoms (30-day trailing "
                   "RavenPack avg_sentiment, news_count) and how the two are integrated on each side, tested against "
                   "'ret_fwd_1'.")
        gf.backstory = gf.backstory + "\n\nNEWS SENTIMENT DATA (you also handle this domain):\n" + gs.backstory
        gf.tools = schema_tools + [explore_variable, evaluate_rulebook, sentiment_split]

    def history_text() -> str:
        if not S["ace_history"]:
            return "(none yet: this is round 1)"
        lines = [(f"Round {h['round']}: {h['error']}" if h.get("error") else
                  f"Round {h['round']}: objective {h['objective']:+.4f} (t {h['t']:+.2f}; BUY {h['avg_buy']:.1f} / SELL "
                  f"{h['avg_sell']:.1f} names; integration BUY {h['ops'][0]}, SELL {h['ops'][1]}); decision {h['decision']}")
                 for h in S["ace_history"]]
        ok = [h for h in S["ace_history"] if not h.get("error")]
        if ok:
            b = max(ok, key=lambda h: h["objective"])
            lines.append(f"Best so far: round {b['round']} ({b['objective']:+.4f}).")
        return "\n".join(lines)

    def counter_guard(name: str, need: int, role: str):
        st = {"start": 0, "tries": 0}

        def reset():
            st["start"], st["tries"] = S["backtests"][name], 0

        def guard(output):
            st["tries"] += 1
            k = S["backtests"][name] - st["start"]
            if k >= need or st["tries"] > 2:
                if k < need:
                    S["guardrail_log"].append({"role": role, "tool": name, "calls": k, "accepted": "after retries"})
                return True, output
            S["guardrail_log"].append({"role": role, "tool": name, "calls": k, "accepted": False})
            return False, (f"Rejected: call {name} at least {need} time(s) on NEW candidates (cached repeats do not "
                           f"count; so far {k}) and base your answer on the results.")
        return guard, reset

    gf_guard, gf_reset = counter_guard("evaluate_rulebook", 4 if single_generator else 2, gf.role)
    gs_guard, gs_reset = counter_guard("evaluate_rulebook", 2, "Alternative Data Quant Developer")
    rf_guard, rf_reset = counter_guard("try_deltas", 1, "Strategy Reflector")

    def v7_problems(rb: dict, quoted) -> list[str]:
        out = []
        ev = evaluate(rb, *S["window"], S["Q"], full=True)
        O = ev["operators"]
        for side in ("BUY", "SELL"):
            T = O[(O.side == side) & (O.avg_names >= MIN_NAMES) & (O.min_names >= 1)]
            chosen = O[(O.side == side) & (O.operator == rb["integration"][side.lower()])]
            if len(T) and len(chosen):
                b = T.loc[T.edge.idxmax()]
                c = chosen.iloc[0]
                if c.edge < b.edge - OP_TOL:
                    out.append(f"{side}: the INTEGRATION OPERATORS table for these atoms shows {b.operator} (edge "
                               f"{b.edge:+.4f}, {b.avg_names} names) above your {c.operator} ({c.edge:+.4f}). Choose the "
                               f"operator the evidence supports (or change the atoms so that your operator is best).")
        if rb["fundamental"]["buy"] and rb["fundamental"]["sell"]:
            fo = copy.deepcopy(rb)
            fo["integration"] = {"buy": "F_ONLY", "sell": "F_ONLY"}
            f_obj = evaluate(fo, *S["window"], S["Q"], full=False)["objective"]
            if not quoted(f_obj):
                out.append(f"the rationale must state the fundamentals-only objective (F_ONLY on both sides: "
                           f"{f_obj:+.4f}) next to this rulebook's, and what sentiment adds or does not add on each side.")
        return out

    def used_atoms(rb: dict) -> list[tuple]:
        """(side, atom) pairs the compiled rule actually uses (a veto uses the other side's atoms)."""
        out = []
        for side in ("buy", "sell"):
            other, op = ("sell" if side == "buy" else "buy"), rb["integration"][side]
            if op in ("AND", "OR", "F_VETO", "F_ONLY"):
                out += [(side, a) for a in rb["fundamental"][side]]
            if op in ("AND", "OR", "S_VETO", "S_ONLY"):
                out += [(side, a) for a in rb["sentiment"][side]]
            if op == "F_VETO":
                out += [(other, a) for a in rb["sentiment"][other]]
            if op == "S_VETO":
                out += [(other, a) for a in rb["fundamental"][other]]
        seen, uniq = set(), []
        for side, a in out:
            k = (side, a["var"], a["op"], a["pct"])
            if k not in seen:
                seen.add(k)
                uniq.append((side, a))
        return uniq

    def v8_problems(rb: dict, raw: dict, quoted) -> list[str]:
        out = []
        start, end = S["window"]
        ev = evaluate(rb, start, end, S["Q"], full=True)
        O = ev["operators"]
        for side in ("BUY", "SELL"):
            V = O[(O.side == side) & (O.avg_names >= MIN_NAMES) & (O.min_names >= 1)]
            ch = O[(O.side == side) & (O.operator == rb["integration"][side.lower()])]
            if not len(V) or not len(ch):
                continue
            # one rule: the simplest valid operator whose edge is within MAT of the best valid operator
            c, b = ch.iloc[0], V.loc[V.edge.idxmax()]
            C = V[V.edge >= b.edge - MAT]
            simplest = C.operator.map(COMPLEXITY).min()
            ok_ops = set(C[C.operator.map(COMPLEXITY) == simplest].operator)
            if c.operator not in ok_ops:
                r = C[C.operator.isin(ok_ops)].sort_values("edge").iloc[-1]
                why = ("it is the best operator" if r.operator == b.operator else
                       f"it is the simplest operator within {MAT:.3f} of the best ({b.operator}, {b.edge:+.4f})")
                tail = (" Then say plainly that sentiment adds no material edge on this side, or change the atoms "
                        "(sentiment_split shows where sentiment separates names)." if r.operator in ("F_ONLY", "S_ONLY") else "")
                out.append(f"{side}: use {r.operator} (edge {r.edge:+.4f}, {r.avg_names} names): {why}; your {c.operator} "
                           f"has {c.edge:+.4f}.{tail}")
        if rb["fundamental"]["buy"] and rb["fundamental"]["sell"]:
            fo = copy.deepcopy(rb)
            fo["integration"] = {"buy": "F_ONLY", "sell": "F_ONLY"}
            f_obj = evaluate(fo, start, end, S["Q"], full=False)["objective"]
            if not quoted(f_obj):
                out.append(f"the rationale must state the fundamentals-only objective (F_ONLY on both sides: {f_obj:+.4f}).")
        import sqlite3
        P = panel(start, end)
        con = sqlite3.connect(":memory:")
        P.to_sql("x", con, index=False)
        c = ev["compiled"]
        ov = pd.read_sql_query(f"SELECT SUM(CASE WHEN ({c['BUY']}) AND ({c['SELL']}) THEN 1 ELSE 0 END) AS n FROM x", con).n.iloc[0]
        con.close()
        if ov and ov > 0:
            out.append(f"BUY and SELL select the same names ({int(ov)} name-months in the training window); make them disjoint.")
        used = {a["var"] for d in ("fundamental", "sentiment") for side in ("buy", "sell") for a in rb[d][side]}
        if (miss := sorted(used - S["explored"])):
            out.append(f"variables {miss} were never explored (explore_variable / sentiment_split): explore them or drop them.")
        legs = raw.get("legs") if isinstance(raw, dict) else None
        atoms = used_atoms(rb)
        astats = atom_stats(rb)
        if not isinstance(legs, list) or not legs:
            out.append('add "legs": one entry per atom with leg, mechanism, evidence, textbook_sign, risk (see RATIONALE FORMAT).')
        else:
            text = [json.dumps(l) if not isinstance(l, str) else l for l in legs]
            for side, a in atoms:
                if not any(a["var"] in t and side in t.lower() for t in text):
                    out.append(f"no legs entry for {side.upper()} {a['var']} {a['op']} p{a['pct']}.")
            for l in legs:
                if not isinstance(l, dict) or not all(str(l.get(k, "")).strip() for k in ("mechanism", "evidence", "textbook_sign", "risk")):
                    out.append(f"legs entry {str(l)[:60]} needs non-empty mechanism, evidence, textbook_sign and risk.")
                    continue
                nums = [float(x) for x in re.findall(r"[-+]?\d*\.\d+", l["evidence"])]
                bad = [x for x in nums if not any(abs(x - y) <= 6e-5 for y in S["seen_nums"])]
                if bad:
                    out.append(f"legs '{l.get('leg')}': numbers {bad[:4]} do not appear in any tool output; copy them exactly.")
                lt = str(l.get("leg", "")).lower()
                mine = [r for r in astats if r["var"] in lt and r["side"].lower() in lt
                        and (r["op"] in lt or len([q for q in astats if q["var"] == r["var"] and q["side"] == r["side"]]) == 1)]
                if not mine:
                    out.append(f"legs entry '{l.get('leg')}' is not an atom the final rule uses (used: "
                               f"{[r['side'] + ' ' + r['atom'] for r in astats]}); describe only the atoms the rule uses, "
                               f"named like 'BUY mve > p80'.")
                for r in mine[:1]:
                    if not any(abs(x - r["edge"]) <= 6e-5 for x in nums):
                        out.append(f"legs '{l.get('leg')}': evidence must quote this atom's OWN edge ({r['edge']:+.4f}, "
                                   f"t {r['t']:+.2f}, from ATOMS ON THEIR OWN), not the whole side's edge.")
                    bet_high = (r["side"] == "BUY") == (r["op"] == ">")
                    agrees = (TEXTBOOK[r["var"]] > 0) == bet_high
                    ts = str(l.get("textbook_sign", "")).lower()
                    if not agrees and not any(w in ts for w in AGAINST_WORDS):
                        out.append(f"legs '{l.get('leg')}': this leg bets on {'HIGH' if bet_high else 'LOW'} {r['var']}, "
                                   f"which is the OPPOSITE of the textbook sign (see TEXTBOOK SIGNS); textbook_sign must "
                                   f"say so and what that implies (regime bet, proxy for something else, ...).")
                blob = json.dumps(l).lower()
                if "significan" in blob and "not significan" not in blob:
                    ts = [abs(float(x)) for x in re.findall(r"\bt\s*[=:]?\s*([-+]?\d+\.\d+)", json.dumps(l))]
                    if not ts or max(ts) < 2:
                        out.append(f"legs '{l.get('leg')}' calls something significant without a cited |t| >= 2.")
        return out

    def curator_guard(output):
        S["_cur_tries"] += 1
        try:
            rb = normalize(str(output))
            from .b1_v6 import find_json
            raw = find_json(str(output))
            ev = evaluate(rb, *S["window"], S["Q"], full=False)
            probs = problems(rb, ev)
            if ("eval", rule_key(rb)) not in S["tested"]:
                probs.append("this exact rulebook was never evaluated: call evaluate_rulebook on it first.")
            o = ev["objective"]
            nums = [float(x) for x in re.findall(r"[-+]?\d*\.\d+|\d+", rb.get("rationale", "") + json.dumps(raw.get("legs", "")))]
            quoted = lambda v: any(abs(x - v) <= 6e-5 or abs(x / 100 - v) <= 6e-5 for x in nums)
            if not quoted(o):
                probs.append(f"the rationale must quote this rulebook's objective ({o:+.4f}) and the operator / "
                             f"interaction numbers that justify the integration.")
            probs += v8_problems(rb, raw, quoted)
            okd = [(v["objective"], k[1]) for k, v in S["tested"].items() if k[0] == "eval" and v.get("ok")]
            if okd:
                bo, bk = max(okd)
                if bo > o + BEST_GAP and bk != rule_key(rb):
                    probs.append(f"an acceptable rulebook with a higher objective was already evaluated ({bo:+.4f} vs "
                                 f"your {o:+.4f}): {bk}. Adopt it (or something better), re-evaluate it with "
                                 f"evaluate_rulebook and write its rationale and legs.")
        except (RuleError, ValueError, TypeError) as e:
            probs = [f"invalid rulebook JSON: {e}"]
        if not probs or S["_cur_tries"] > 3:
            if probs:
                S["guardrail_log"].append({"role": "Rulebook Curator", "check": "; ".join(probs)[:300], "accepted": "after retries"})
            return True, output
        S["guardrail_log"].append({"role": "Rulebook Curator", "check": "; ".join(probs)[:300], "accepted": False})
        return False, "Rejected. Fix ALL of these and resubmit the complete rulebook JSON:\n- " + "\n- ".join(probs)

    def exploration_text() -> str:
        ex = [v for k, v in S["cache"].items() if k[0] == "explore"]
        return ("\nEXPLORATION RESULTS (already run; do not explore these variables again):\n" + "\n\n".join(ex)) if ex else ""

    def ledger_text(limit: int = 15) -> str:
        done = sorted(((v["objective"], v.get("ok"), json.loads(k[1])) for k, v in S["tested"].items() if k[0] == "eval"),
                      key=lambda x: -x[0])[:limit]
        return ("\nRULEBOOKS ALREADY EVALUATED (best first; re-evaluating one is redundant; 'ok' = acceptable as final: "
                "enough names, BUY and SELL disjoint):\n"
                + "\n".join(f"- {o:+.4f} {'ok' if ok else 'NOT ok'}: {json.dumps(r)}" for o, ok, r in done)) if done else ""

    def agenda_text() -> str:
        tr = tried_sets(S)
        rb = S["rb"]
        lines = []
        if (un := sorted({*FUND_VARS, "avg_sentiment"} - S["explored"])):
            lines.append(f"- variables never explored: {un}")
        if rb:
            for d in ("fundamental", "sentiment"):
                for side in ("buy", "sell"):
                    for a in rb[d][side]:
                        nb = [p for p in (a["pct"] - 10, a["pct"] - 5, a["pct"] + 5, a["pct"] + 10)
                              if 1 <= p <= 99 and (side, a["var"], a["op"], p) not in tr["atoms"]]
                        if nb:
                            lines.append(f"- {d}.{side} {a['var']} {a['op']}: untested cutoffs p{nb}")
            for side in ("buy", "sell"):
                used = {a["var"] for a in rb["fundamental"][side]}
                extra = [v for v in FUND_VARS if v not in used]
                if extra and not any(k[0] == side and k[1] in extra for k in tr["atoms"]):
                    lines.append(f"- fundamental.{side}: an extra atom on {extra} was never tried")
                if (left := [o for o in OPS if o not in tr["ops"][side]]):
                    lines.append(f"- integration.{side}: operators never tried {left}")
            if (mn := [m for m in (1, 3, 5) if m not in tr["min_news"]]):
                lines.append(f"- sentiment.min_news never tried: {mn}")
        if not any(k[0] == "split" for k in S["cache"]):
            lines.append("- sentiment_split has not been run on the current fundamental rule")
        return ("\nSEARCH AGENDA (untested directions; test NEW candidates, not repeats):\n" + "\n".join(lines)) if lines else ""

    def converged() -> bool:
        obj = [h.get("objective", float("-inf")) for h in S["ace_history"]]
        return len(obj) > PATIENCE and max(obj[-PATIENCE:]) <= max(obj[:-PATIENCE]) + 1e-4

    def run_ace_loop(training_start, training_end, iterations=None):
        S["window"] = (training_start, training_end)
        S["Q"] = percentiles(training_start, training_end)
        for i in range(1, max_rounds + 1):
            print(f"\n--- ACE Iteration {i} (v8) ---")
            S["round"], S["_cur_tries"] = i, 0
            cur_json = json.dumps({k: S["rb"][k] for k in ("fundamental", "sentiment", "integration")}) if S["rb"] else "(none yet)"
            common = (f"\n{OBJECTIVE_NOTE}\nAll tools only see the training window {training_start} .. {training_end}.\n"
                      f"{SCHEMA_NOTE}\nSCORE HISTORY:\n{history_text()}\nCURRENT MASTER RULEBOOK JSON: {cur_json}\n"
                      "Identical tool calls are refused and count as redundant: plan your candidates, then test them."
                      + (exploration_text() + agenda_text() + ledger_text() if i > 1 else ""))
            if i > 1:                    # no_reexplore: drop explore_variable once every variable was explored
                if S["explored"] >= {*FUND_VARS, "avg_sentiment"}:
                    gf.tools = [t for t in gf.tools if t.name != "explore_variable"]
                    gs.tools = [t for t in gs.tools if t.name != "explore_variable"]
            gf_reset(); gs_reset()
            if single_generator:
                ex = ("Use explore_variable for each variable you consider (once each: mve, bm, mom12m, avg_sentiment), "
                      if i == 1 else "The exploration results are below (do not explore again); pick NEW candidates "
                      "from the SEARCH AGENDA, ")
                gen_task = Task(
                    description=(f"Round {i}. Improve the WHOLE rulebook: the FUNDAMENTAL part (fundamental.buy / "
                                 f"fundamental.sell atoms), the SENTIMENT part (sentiment.buy / sentiment.sell atoms, "
                                 f"min_news) and how they are INTEGRATED on each side. {ex}run sentiment_split on the "
                                 f"current fundamental rule for each side (once per fundamental rule), then "
                                 f"evaluate_rulebook on at least 4 complete candidate rulebooks; read the INTEGRATION "
                                 f"OPERATORS and INTERACTION tables to see whether sentiment adds to the fundamental names "
                                 f"(and on which side), or works better on its own." + common),
                    expected_output="The best fundamental atoms, sentiment atoms, min_news and integration operator per "
                                    "side as JSON, with the evaluate_rulebook numbers (objective, edges, names, operator "
                                    "and interaction rows) that support them, and the percentile rows they came from.",
                    agent=gf, guardrail=gf_guard, guardrail_max_retries=3)
            fund_task = Task(
                description=(f"Round {i}. Improve the FUNDAMENTAL part (fundamental.buy / fundamental.sell atoms) of the "
                             f"rulebook. {'Use explore_variable for each fundamental variable you consider (once each), ' if i == 1 else 'The exploration results are below (do not explore again); pick NEW candidates from the SEARCH AGENDA, '}"
                             f"then evaluate_rulebook on at least 2 complete candidate rulebooks (keep the current "
                             f"sentiment part; in round 1 use integration F_ONLY on both sides)." + common),
                expected_output="The best fundamental atoms as JSON, with the evaluate_rulebook numbers (objective, "
                                "edges, names) that support each atom, and the percentile rows they came from.",
                agent=gf, guardrail=gf_guard, guardrail_max_retries=3)
            sent_task = Task(
                description=(f"Round {i}. Improve the SENTIMENT part (sentiment.buy / sentiment.sell atoms, min_news) and "
                             f"study how it should be INTEGRATED with the fundamental part. Run sentiment_split on the "
                             f"current fundamental rule for each side (once per fundamental rule){', and explore_variable on avg_sentiment (once)' if i == 1 else ''}; "
                             f"then evaluate_rulebook on at least 2 NEW complete candidate rulebooks; read "
                             f"the INTEGRATION OPERATORS and INTERACTION tables to see whether sentiment adds to the "
                             f"fundamental names (and on which side), or works better on its own." + common),
                expected_output="The best sentiment atoms and min_news as JSON, the recommended integration operator for "
                                "each side, and the operator / interaction numbers that support them.",
                agent=gs, guardrail=gs_guard, guardrail_max_retries=3)
            rf_reset()
            reflect_task = Task(
                description=("Turn the generators' proposals into DELTA UPDATES to the current master rulebook JSON and "
                             "test them with try_deltas (each delta alone and all together). Consider the generators' "
                             "atoms, the integration operator of each side (use the INTEGRATION OPERATORS table), and "
                             "min_news. In round 1 there is no master rulebook yet: evaluate complete candidate rulebooks "
                             "with evaluate_rulebook instead." + common),
                expected_output="A list of delta updates as JSON ({path, value}), each with the objective before and after "
                                "from try_deltas, and which ones to keep.",
                agent=refl, context=([gen_task] if single_generator else [fund_task, sent_task]),
                guardrail=(rf_guard if S["rb"] is not None else None), guardrail_max_retries=3)
            curate_task = Task(
                description=(f"Round {i} of at most {max_rounds}. Write the new MASTER RULEBOOK as one JSON object in a "
                             f"```json block (schema below), keeping only deltas that raised the objective (or reverting "
                             f"to a better earlier rulebook from the score history). Fill 'rationale' with the economic "
                             f"mechanism of each part and the numbers that justify it: this rulebook's objective (from "
                             f"evaluate_rulebook), the fundamentals-only objective, the operator rows and interaction rows "
                             f"that chose the integration of each side. If sentiment does not add to the fundamental names "
                             f"on a side, say so."
                             + (f" Use sentiment on a side only if its operator beats the simpler F_ONLY / S_ONLY by at "
                                f"least {MAT:.3f} per month (the code checks this); otherwise use the simpler operator and say "
                                f"so. State the fundamentals-only objective (F_ONLY on both sides). BUY and SELL must not "
                                f"select the same names. Do not finish more than {BEST_GAP:.3f} below the best acceptable ('ok') "
                                f"rulebook in the ledger. Before writing the legs, call describe_selection for each side of "
                                f"the final rulebook.\n" + LEGS_NOTE)
                             + f" Fill 'provenance' with where each atom came from (explore_variable row / "
                             f"evaluate_rulebook result). The final rulebook must have been evaluated with "
                             f"evaluate_rulebook exactly as written, and each side must select >= {MIN_NAMES} names per "
                             f"month on average and >= 1 every month. After the JSON block, write exactly one line "
                             f"'DECISION: CONTINUE' or 'DECISION: STOP' (STOP takes effect from round {min_rounds})." + common),
                expected_output="A ```json block with the complete master rulebook (including \"legs\"), then DECISION: CONTINUE or DECISION: STOP.",
                agent=cur, context=[reflect_task], guardrail=curator_guard, guardrail_max_retries=4)
            if single_generator:
                tasks, agents = [gen_task, reflect_task, curate_task], [gf, refl, cur]
            else:
                tasks, agents = [fund_task, sent_task, reflect_task, curate_task], [gf, gs, refl, cur]
            out = str(Crew(agents=agents, tasks=tasks, process=Process.sequential, verbose=False).kickoff())
            dec = decision(out)
            h = {"round": i, "decision": dec}
            try:
                rb = normalize(out)
                ev = evaluate(rb, training_start, training_end, S["Q"], full=False)
                S["rb"] = rb
                from .b1_v6 import find_json
                legs = (find_json(out) or {}).get("legs") or []
                shown = copy.deepcopy(rb)
                shown["rationale"] = (rb.get("rationale") or "") + "".join(
                    f"\n- {l.get('leg')}: mechanism: {l.get('mechanism')} Evidence: {l.get('evidence')} Textbook sign: "
                    f"{l.get('textbook_sign')} Risk: {l.get('risk')}" for l in legs if isinstance(l, dict))
                S["rulebooks"][i] = render(shown, ev, S["Q"])
                h.update({k: ev[k] for k in ("objective", "t", "positive_months", "months", "avg_buy", "avg_sell",
                                             "min_buy", "min_sell")},
                         BUY=ev["compiled"]["BUY"], SELL=ev["compiled"]["SELL"],
                         ops=(rb["integration"]["buy"], rb["integration"]["sell"]), problems=problems(rb, ev),
                         rulebook_json={k: rb[k] for k in ("fundamental", "sentiment", "integration")})
            except (RuleError, ValueError, TypeError) as e:
                h["error"] = f"the curated rulebook could not be compiled ({e})"
            S["ace_history"].append(h)
            print(f"    round {i}: objective {h.get('objective')} decision {dec}")
            if i >= min_rounds and dec == "STOP":
                break
            if i >= min_rounds and converged():
                S["stopped_by"] = f"converged (no improvement in {PATIENCE} rounds)"
                print(f"    {S['stopped_by']}")
                break
        ok = [h for h in S["ace_history"] if not h.get("error")]
        if not ok:
            raise RuntimeError("v8: no round produced a valid rulebook")
        clean = [h for h in ok if not h["problems"]] or ok
        best = max(clean, key=lambda h: (round(h["objective"], 6), h["round"]))      # ties: the latest round
        if best is not S["ace_history"][-1]:
            S["reverted_to_round"] = best["round"]
            print(f"    final rulebook: round {best['round']} ({best['objective']:+.4f})")
        return S["rulebooks"][best["round"]]

    ns["run_ace_loop"] = run_ace_loop
    ns["_v8"] = {"tools": T, "curator_guard": curator_guard, "v8_problems": v8_problems, "agenda": agenda_text}
    return ns
