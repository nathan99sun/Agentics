"""Benchmark (1), v6 arm: a structured (JSON) rulebook with explicit integration operators.

v2-v5 had the agents write the unified rule as free text. "Integration" then meant appending a sentiment clause to a
fundamental rule, and the judge (P5) saw that the structure was asserted, not argued from evidence. v6 keeps the ACE
loop (generators -> Reflector -> Curator, then the zero-shot Evaluator) and v5's process rules (objective, window lock,
signed edges, convergence, keep-best, zero-shot fidelity, decision-date count tool) but changes what the agents edit:

  json_rulebook          the rulebook is a JSON object: fundamental BUY/SELL atoms, sentiment BUY/SELL atoms (+ min_news),
                         an integration operator per side, rationale and provenance. Atoms are {var, op, pct}: a
                         threshold is a percentile of the training window, converted to its value by code. The code
                         compiles the JSON into the boolean rule, so every threshold is traceable, every rule is
                         executable and NULL-safe, and the text rulebook / judge / out-of-sample evaluation all see the
                         same compiled rule.
  integration_operators  per side: AND, OR, F_VETO (fundamentals select, names whose sentiment points the other way are
                         removed), S_VETO (the reverse), F_ONLY, S_ONLY.
  interaction_table      evaluate_rulebook reports, for every operator, the edge of each side, and how the fundamental
                         names perform when sentiment agrees / disagrees / is neutral / is missing.
  delta_tool             try_deltas applies JSON delta updates ({"path": "integration.buy", "value": "F_VETO"}) one at a
                         time to the current rulebook and reports the objective before and after each.
  lean_tools             three analysis tools (explore_variable, evaluate_rulebook, try_deltas) replace the raw SQL,
                         condition testers, backtests, grids and integration tools; identical calls return the cached
                         result.
"""
from __future__ import annotations

import copy
import json
import re

import numpy as np
import pandas as pd

from .b1_ace_pipeline import MODEL
from .b1_revised import FUND_VARS, SENT_VARS
from .b1_v2 import (MIN_NAMES, OBJECTIVE_NOTE, PATIENCE, SIGN_NOTE, V5_FIXES, apply_rule, decision, monthly, panel,
                    v2_namespace)

V6_FIXES = (*V5_FIXES, "json_rulebook", "integration_operators", "interaction_table", "delta_tool", "lean_tools")
# v7 (after the first v6 judge, 2026-12-18: P5/P9 = 1 because the Curator kept an operator its own table showed was worse
# and the rationale left out that fundamentals alone scored higher):
#   operator_argmax  each side's operator must be the best valid one (>= MIN_NAMES names on average, >= 1 every month)
#                    in the INTEGRATION OPERATORS table for the rulebook's atoms, within OP_TOL. Because LONG-SHORT =
#                    BUY edge + SELL edge, this also maximizes the objective for the given atoms.
#   baseline_quote   the rationale quotes the fundamentals-only objective (F_ONLY on both sides) next to the final one
#                    and the operator rows of the chosen operators; the mechanism of each leg is tied to the interaction table
V7_FIXES = (*V6_FIXES, "operator_argmax", "baseline_quote")
OP_TOL = 0.0005
OPS = {"AND": "fundamentals AND sentiment both select the name",
       "OR": "fundamentals OR sentiment selects the name",
       "F_VETO": "fundamentals select; names whose sentiment points the other way are removed",
       "S_VETO": "sentiment selects; names whose fundamentals point the other way are removed",
       "F_ONLY": "fundamentals only (sentiment not used on this side)",
       "S_ONLY": "sentiment only (fundamentals not used on this side)"}
SCHEMA_NOTE = """RULEBOOK JSON SCHEMA (the only rule format; the code compiles it into the boolean rule):
{"fundamental": {"buy": [ATOM, ...], "sell": [ATOM, ...]},
 "sentiment":   {"buy": [ATOM, ...], "sell": [ATOM, ...], "min_news": INT},
 "integration": {"buy": OP, "sell": OP},
 "rationale": "TEXT", "provenance": {"<var op pct>": "TEXT", ...}}
ATOM = {"var": NAME, "op": ">" or "<", "pct": INT 1..99}: the condition 'var > (or <) its pct-th percentile over the
  training window' (pooled month-end cross-sections; for avg_sentiment, among firms with news). Atoms in a list are
  joined with AND. Fundamental NAME: mve, bm, mom12m. Sentiment NAME: avg_sentiment.
min_news: a sentiment condition only applies to firms with at least min_news news items in the trailing 30 days.
OP (per side): """ + "; ".join(f"{k} = {v}" for k, v in OPS.items()) + """.
A domain that the chosen OPs do not use may have empty lists."""


class RuleError(ValueError):
    pass


# ---------------------------------------------------------------------------------------------------------------
# Rulebook: parse, validate, compile
# ---------------------------------------------------------------------------------------------------------------
def percentiles(start: str, end: str) -> dict:
    """{var: {pct: value}} over the training window (avg_sentiment among firms with news), 4 significant digits."""
    P = panel(start, end)
    out = {}
    for v in (*FUND_VARS, "avg_sentiment"):
        x = (P.loc[P.news_count >= 1, v] if v == "avg_sentiment" else P[v]).dropna()
        out[v] = {p: float(f"{x.quantile(p / 100):.4g}") for p in range(1, 100)}
    return out


def find_json(text: str):
    """The last JSON object in a text (a ```json block if there is one)."""
    text = str(text)
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    cands = blocks[::-1] or [text[text.find("{"): text.rfind("}") + 1]]
    for c in cands:
        try:
            return json.loads(c)
        except Exception:
            continue
    raise RuleError("no JSON object found (put the rulebook JSON in a ```json block)")


def _atoms(lst, allowed, where) -> list[dict]:
    if not isinstance(lst, list):
        raise RuleError(f"{where} must be a list of atoms")
    out = []
    for a in lst:
        if isinstance(a, (list, tuple)) and len(a) == 3:
            a = {"var": a[0], "op": a[1], "pct": a[2]}
        if not isinstance(a, dict) or set(a) - {"var", "op", "pct"}:
            raise RuleError(f"{where}: each atom is {{\"var\", \"op\", \"pct\"}}, got {a}")
        if a.get("var") not in allowed:
            raise RuleError(f"{where}: var must be one of {list(allowed)}, got {a.get('var')!r}")
        if a.get("op") not in (">", "<"):
            raise RuleError(f"{where}: op must be '>' or '<', got {a.get('op')!r}")
        try:
            pct = int(a.get("pct"))
        except Exception:
            raise RuleError(f"{where}: pct must be an integer 1..99, got {a.get('pct')!r}")
        if not 1 <= pct <= 99:
            raise RuleError(f"{where}: pct must be 1..99, got {pct}")
        out.append({"var": a["var"], "op": a["op"], "pct": pct})
    return out


def normalize(rb) -> dict:
    """Validated canonical rulebook (raises RuleError with a message the agent can act on)."""
    if isinstance(rb, str):
        rb = find_json(rb)
    if not isinstance(rb, dict):
        raise RuleError("the rulebook must be a JSON object")
    f, s, i = rb.get("fundamental") or {}, rb.get("sentiment") or {}, rb.get("integration") or {}
    out = {"fundamental": {"buy": _atoms(f.get("buy", []), FUND_VARS, "fundamental.buy"),
                           "sell": _atoms(f.get("sell", []), FUND_VARS, "fundamental.sell")},
           "sentiment": {"buy": _atoms(s.get("buy", []), ("avg_sentiment",), "sentiment.buy"),
                         "sell": _atoms(s.get("sell", []), ("avg_sentiment",), "sentiment.sell"),
                         "min_news": int(s.get("min_news", 1) or 1)},
           "integration": {"buy": str(i.get("buy", "")).upper(), "sell": str(i.get("sell", "")).upper()},
           "rationale": str(rb.get("rationale", "")), "provenance": rb.get("provenance") or {}}
    if not 1 <= out["sentiment"]["min_news"] <= 20:
        raise RuleError("sentiment.min_news must be 1..20")
    for side in ("buy", "sell"):
        op = out["integration"][side]
        if op not in OPS:
            raise RuleError(f"integration.{side} must be one of {list(OPS)}, got {op!r}")
        need_f = op != "S_ONLY"
        need_s = op != "F_ONLY"
        other = "sell" if side == "buy" else "buy"
        if need_f and not out["fundamental"][side]:
            raise RuleError(f"integration.{side} = {op} needs fundamental.{side} atoms")
        if need_s and not out["sentiment"][side]:
            raise RuleError(f"integration.{side} = {op} needs sentiment.{side} atoms")
        if op == "F_VETO" and not out["sentiment"][other]:
            raise RuleError(f"F_VETO on {side} removes names that sentiment.{other} selects; sentiment.{other} is empty")
        if op == "S_VETO" and not out["fundamental"][other]:
            raise RuleError(f"S_VETO on {side} removes names that fundamental.{other} selects; fundamental.{other} is empty")
    return out


def rule_key(rb: dict) -> str:
    core = {k: rb[k] for k in ("fundamental", "sentiment", "integration")}
    return json.dumps(core, sort_keys=True)


def _atom_sql(a: dict, Q: dict) -> str:
    return f"{a['var']} {a['op']} {Q[a['var']][a['pct']]}"


def parts(rb: dict, Q: dict) -> dict:
    """The four domain conditions: F_buy, F_sell (fundamentals), S_buy, S_sell (sentiment, NULL-safe)."""
    out = {}
    for side in ("buy", "sell"):
        fa = rb["fundamental"][side]
        out[f"F_{side}"] = "(" + " AND ".join(_atom_sql(a, Q) for a in fa) + ")" if fa else None
        sa = rb["sentiment"][side]
        out[f"S_{side}"] = (f"(news_count >= {rb['sentiment']['min_news']} AND "
                            + " AND ".join(_atom_sql(a, Q) for a in sa) + ")") if sa else None
    return out


def combine(op: str, side: str, p: dict) -> str | None:
    other = "sell" if side == "buy" else "buy"
    F, S, Fo, So = p[f"F_{side}"], p[f"S_{side}"], p[f"F_{other}"], p[f"S_{other}"]
    expr = {"AND": F and S and f"{F} AND {S}", "OR": F and S and f"({F} OR {S})",
            "F_VETO": F and So and f"{F} AND NOT {So}", "S_VETO": S and Fo and f"{S} AND NOT {Fo}",
            "F_ONLY": F, "S_ONLY": S}[op]
    return expr or None


def compile_rule(rb: dict, Q: dict) -> dict:
    p = parts(rb, Q)
    return {"BUY": combine(rb["integration"]["buy"], "buy", p), "SELL": combine(rb["integration"]["sell"], "sell", p),
            **p}


def describe_atoms(lst: list[dict], Q: dict) -> str:
    return " AND ".join(f"{a['var']} {a['op']} {Q[a['var']][a['pct']]} (p{a['pct']})" for a in lst) or "(none)"


# ---------------------------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------------------------
def _t(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 1 and x.std(ddof=1) > 0 else float("nan")


def side_stats(P: pd.DataFrame, expr: str | None, side: str) -> dict:
    if not expr:
        return {}
    m = monthly(apply_rule(P, expr if side == "buy" else "0", expr if side == "sell" else "0"))
    e = m.buy_edge if side == "buy" else m.sell_short_edge
    n = m.n_buy if side == "buy" else m.n_sell
    return {"edge": float(e.mean()), "t": _t(e), "avg_names": float(n.mean()), "min_names": int(n.min())}


def interaction(P: pd.DataFrame, p: dict, side: str) -> pd.DataFrame:
    """Among the names fundamentals select on this side: edge when sentiment agrees / disagrees / neither / no news."""
    other = "sell" if side == "buy" else "buy"
    F = p[f"F_{side}"]
    if not F:
        return pd.DataFrame()
    S_agree, S_disagree = p[f"S_{side}"] or "0", p[f"S_{other}"] or "0"
    import sqlite3
    con = sqlite3.connect(":memory:")
    P.to_sql("x", con, index=False)
    X = pd.read_sql_query(f"SELECT datadate, ret_fwd_1, CASE WHEN {F} THEN 1 ELSE 0 END AS f, "
                          f"CASE WHEN {S_agree} THEN 1 ELSE 0 END AS ag, CASE WHEN {S_disagree} THEN 1 ELSE 0 END AS dis, "
                          f"news_count FROM x", con)
    con.close()
    X["u"] = X.groupby("datadate").ret_fwd_1.transform("mean")
    X["edge"] = (X.ret_fwd_1 - X.u) * (1 if side == "buy" else -1)
    X = X[X.f == 1]
    groups = {"sentiment agrees": X.ag == 1, "sentiment disagrees": X.dis == 1,
              "news but neither": (X.ag == 0) & (X.dis == 0) & (X.news_count >= 1), "no news": X.news_count == 0}
    rows = []
    for g, mask in groups.items():
        G = X[mask].groupby("datadate").edge.mean()
        n = X[mask].groupby("datadate").size()
        rows.append({"fundamental names where": g, "avg_names": round(n.sum() / X.datadate.nunique(), 1) if len(X) else 0,
                     "months": len(G), "edge": round(G.mean(), 4) if len(G) else np.nan, "t": round(_t(G), 2)})
    return pd.DataFrame(rows)


def evaluate(rb: dict, start: str, end: str, Q: dict, full: bool = True) -> dict:
    P = panel(start, end)
    c = compile_rule(rb, Q)
    m = monthly(apply_rule(P, c["BUY"], c["SELL"]))
    ls = m.long_short
    res = {"compiled": c, "objective": float(ls.mean()), "t": _t(ls), "positive_months": int((ls > 0).sum()),
           "months": len(ls), "avg_buy": float(m.n_buy.mean()), "avg_sell": float(m.n_sell.mean()),
           "min_buy": int(m.n_buy.min()), "min_sell": int(m.n_sell.min()),
           "buy_edge": float(m.buy_edge.mean()), "sell_edge": float(m.sell_short_edge.mean())}
    if full:
        p = {k: c[k] for k in ("F_buy", "F_sell", "S_buy", "S_sell")}
        rows = []
        for side in ("buy", "sell"):
            for op in OPS:
                st = side_stats(P, combine(op, side, p), side)
                if st:
                    rows.append({"side": side.upper(), "operator": op, "edge": round(st["edge"], 4), "t": round(st["t"], 2),
                                 "avg_names": round(st["avg_names"], 1), "min_names": st["min_names"],
                                 "chosen": "<-" if rb["integration"][side] == op else ""})
        res["operators"] = pd.DataFrame(rows)
        res["interaction"] = {side: interaction(P, p, side) for side in ("buy", "sell")}
    return res


def problems(rb: dict, ev: dict) -> list[str]:
    out = []
    for side, n, mn in (("BUY", ev["avg_buy"], ev["min_buy"]), ("SELL", ev["avg_sell"], ev["min_sell"])):
        if n < MIN_NAMES or mn < 1:
            out.append(f"{side} selects {n:.1f} names per month on average (minimum {mn}); need >= {MIN_NAMES} on "
                       f"average and >= 1 in every training month.")
    return out


def eval_text(rb: dict, ev: dict, Q: dict) -> str:
    c = ev["compiled"]
    s = [f"COMPILED RULE\n- BUY if: {c['BUY']}\n- SELL if: {c['SELL']}",
         f"OBJECTIVE (mean monthly LONG-SHORT over the training window): {ev['objective']:+.4f} (t {ev['t']:+.2f}, "
         f"positive in {ev['positive_months']}/{ev['months']} months); BUY edge {ev['buy_edge']:+.4f}, SELL (short) edge "
         f"{ev['sell_edge']:+.4f}; names per month BUY {ev['avg_buy']:.1f} (min {ev['min_buy']}), SELL {ev['avg_sell']:.1f} "
         f"(min {ev['min_sell']})."]
    if (pr := problems(rb, ev)):
        s.append("NOT ACCEPTABLE AS FINAL: " + " ".join(pr))
    if "operators" in ev and len(ev["operators"]):
        s.append("INTEGRATION OPERATORS (each side on its own; edge = BUY edge or SELL short edge):\n"
                 + ev["operators"].to_string(index=False))
    for side in ("buy", "sell"):
        T = ev.get("interaction", {}).get(side)
        if T is not None and len(T):
            s.append(f"INTERACTION, {side.upper()} side: edge of the names fundamental.{side} selects, split by sentiment "
                     f"(agrees = sentiment.{side} also selects; disagrees = sentiment.{'sell' if side == 'buy' else 'buy'} "
                     f"selects):\n" + T.to_string(index=False))
    return "\n\n".join(s)


# ---------------------------------------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------------------------------------
def render(rb: dict, ev: dict, Q: dict, dec: str | None = None) -> str:
    c = ev["compiled"]
    prov = "\n".join(f"- {k}: {v}" for k, v in (rb.get("provenance") or {}).items()) or "- (none given)"
    auto = "\n".join(f"- {a['var']} {a['op']} {Q[a['var']][a['pct']]} = training-window p{a['pct']} of {a['var']}"
                     for d in ("fundamental", "sentiment") for side in ("buy", "sell") for a in rb[d][side])
    core = {k: rb[k] for k in ("fundamental", "sentiment", "integration")}
    return f"""MASTER RULEBOOK (v6; compiled from the JSON below by code)
1. FUNDAMENTAL RULES (mve, bm, mom12m; thresholds are training-window percentiles)
- BUY if: {describe_atoms(rb['fundamental']['buy'], Q)}
- SELL if: {describe_atoms(rb['fundamental']['sell'], Q)}

2. SENTIMENT RULES (trailing 30-day avg_sentiment, applied only to firms with news_count >= {rb['sentiment']['min_news']})
- BUY if: {describe_atoms(rb['sentiment']['buy'], Q)}
- SELL if: {describe_atoms(rb['sentiment']['sell'], Q)}

3. UNIFIED BOOLEAN INTEGRATION RULE (BUY: {rb['integration']['buy']}, SELL: {rb['integration']['sell']})
- BUY if: {c['BUY']}
- SELL if: {c['SELL']}

4. ECONOMIC RATIONALE
{rb.get('rationale') or '(none given)'}
In-window objective of this rule: {ev['objective']:+.4f} per month (t {ev['t']:+.2f}, positive in {ev['positive_months']}/{ev['months']} months; BUY {ev['avg_buy']:.1f} / SELL {ev['avg_sell']:.1f} names per month).

5. THRESHOLD PROVENANCE
{auto}
Agent notes:
{prov}

RULEBOOK JSON:
```json
{json.dumps(core)}
```""" + (f"\nDECISION: {dec}" if dec else "")


# ---------------------------------------------------------------------------------------------------------------
# Namespace
# ---------------------------------------------------------------------------------------------------------------
def v6_namespace(model: str = MODEL, calls_per_minute: int = 60, min_tests: int = 3, min_rounds: int = 3,
                 max_rounds: int = 10, v7: bool = False) -> dict:
    ns = v2_namespace(model, calls_per_minute, min_tests, min_rounds, max_rounds, v5=True)
    from crewai import Crew, Process, Task                 # the plain Task: v6 sets its own guardrails
    tool, rate_limit, S = ns["tool"], ns["rate_limit"], ns["PIPELINE_STATE"]
    S.update(fixes=list(V7_FIXES if v7 else V6_FIXES), cache={}, rb=None, Q=None, rulebooks={}, evals=0)
    S["backtests"].update(evaluate_rulebook=0, try_deltas=0, explore_variable=0)

    def _blocked():
        return None if S["allow_returns"] else "SECURITY BLOCK: forward returns are not available during zero-shot evaluation."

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
            return "ALREADY RUN (identical result as before):\n" + S["cache"][key]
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
        return out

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
            return f"Error in rulebook JSON: {e}\n{SCHEMA_NOTE}"
        key = ("eval", rule_key(rb))
        if key in S["cache"]:
            return "ALREADY EVALUATED (identical result as before):\n" + S["cache"][key]
        start, end = S["window"]
        ev = evaluate(rb, start, end, S["Q"])
        out = eval_text(rb, ev, S["Q"])
        S["cache"][key] = out
        S["tested"][key] = {"round": S.get("round"), "objective": ev["objective"],
                            "summary": f"objective {ev['objective']:+.4f}"}
        S["backtests"]["evaluate_rulebook"] += 1
        return out

    @tool("try_deltas")
    @rate_limit
    def try_deltas(deltas_json: str) -> str:
        """Test delta updates to the CURRENT master rulebook, each on its own and all together. deltas_json is a JSON
        list of {"path": "...", "value": ...}; path is one of fundamental.buy, fundamental.sell, sentiment.buy,
        sentiment.sell, sentiment.min_news, integration.buy, integration.sell. Reports the objective before and after."""
        if (b := _blocked()):
            return b
        try:
            deltas = json.loads(deltas_json) if isinstance(deltas_json, str) else deltas_json
            if isinstance(deltas, dict):
                deltas = [deltas]
            assert isinstance(deltas, list) and deltas
        except Exception:
            return 'Error: deltas_json must be a JSON list like [{"path": "integration.buy", "value": "F_VETO"}].'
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
                             "BUY/SELL names": f"{ev['avg_buy']:.1f}/{ev['avg_sell']:.1f}", "ok as final": "no" if pr else "yes"})
                S["tested"][("eval", rule_key(rb1))] = {"round": S.get("round"), "objective": ev["objective"],
                                                        "summary": f"objective {ev['objective']:+.4f}"}
            except (RuleError, ValueError, TypeError) as e:
                rows.append({"delta": str(d)[:80], "objective": None, "change": None, "t": None, "BUY/SELL names": "",
                             "ok as final": f"invalid: {e}"})
        try:
            ev = evaluate(all_rb, start, end, S["Q"], full=False)
            S["tested"][("eval", rule_key(all_rb))] = {"round": S.get("round"), "objective": ev["objective"],
                                                       "summary": f"objective {ev['objective']:+.4f}"}
            together = (f"All valid deltas together: objective {ev['objective']:+.4f} (change "
                        f"{ev['objective'] - b_ev['objective']:+.4f}); BUY/SELL names {ev['avg_buy']:.1f}/{ev['avg_sell']:.1f}.")
        except Exception as e:
            together = f"All deltas together: invalid ({e})."
        S["backtests"]["try_deltas"] += 1
        return (f"Current master rulebook objective: {b_ev['objective']:+.4f}.\n" + pd.DataFrame(rows).to_string(index=False)
                + "\n" + together)

    T = {"explore_variable": explore_variable, "evaluate_rulebook": evaluate_rulebook, "try_deltas": try_deltas}
    schema_tools = [t for t in ns["fundamentals_generator"].tools if t.name == "get_database_schema"] + \
                   [t for t in ns["sentiment_generator"].tools if t.name == "get_sentiment_schema"]
    gf, gs, refl, cur = ns["fundamentals_generator"], ns["sentiment_generator"], ns["reflector_agent"], ns["curator_agent"]
    gf.tools = schema_tools[:1] + [explore_variable, evaluate_rulebook]
    gs.tools = schema_tools[1:] + [explore_variable, evaluate_rulebook]
    refl.tools = [evaluate_rulebook, try_deltas]
    cur.tools = [evaluate_rulebook]
    for a in (gf, gs, refl, cur):
        a.backstory = a.backstory + "\n\n" + SIGN_NOTE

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

    gf_guard, gf_reset = counter_guard("evaluate_rulebook", 2, "Fundamental Quant Developer")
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

    def curator_guard(output):
        S["_cur_tries"] += 1
        try:
            rb = normalize(str(output))
            ev = evaluate(rb, *S["window"], S["Q"], full=False)
            probs = problems(rb, ev)
            if ("eval", rule_key(rb)) not in S["tested"]:
                probs.append("this exact rulebook was never evaluated: call evaluate_rulebook on it first.")
            o = ev["objective"]
            nums = [float(x) for x in re.findall(r"[-+]?\d*\.\d+|\d+", rb.get("rationale", ""))]
            quoted = lambda v: any(abs(x - v) <= 6e-5 or abs(x / 100 - v) <= 6e-5 for x in nums)
            if not quoted(o):
                probs.append(f"the rationale must quote this rulebook's objective ({o:+.4f}) and the operator / "
                             f"interaction numbers that justify the integration.")
            if v7:
                probs += v7_problems(rb, quoted)
        except (RuleError, ValueError, TypeError) as e:
            probs = [f"invalid rulebook JSON: {e}"]
        if not probs or S["_cur_tries"] > 3:
            if probs:
                S["guardrail_log"].append({"role": "Rulebook Curator", "check": "; ".join(probs)[:300], "accepted": "after retries"})
            return True, output
        S["guardrail_log"].append({"role": "Rulebook Curator", "check": "; ".join(probs)[:300], "accepted": False})
        return False, "Rejected. Fix ALL of these and resubmit the complete rulebook JSON:\n- " + "\n- ".join(probs)

    def converged() -> bool:
        obj = [h.get("objective", float("-inf")) for h in S["ace_history"]]
        return len(obj) > PATIENCE and max(obj[-PATIENCE:]) <= max(obj[:-PATIENCE]) + 1e-4

    def run_ace_loop(training_start, training_end, iterations=None):
        S["window"] = (training_start, training_end)
        S["Q"] = percentiles(training_start, training_end)
        for i in range(1, max_rounds + 1):
            print(f"\n--- ACE Iteration {i} (v6) ---")
            S["round"], S["_cur_tries"] = i, 0
            cur_json = json.dumps({k: S["rb"][k] for k in ("fundamental", "sentiment", "integration")}) if S["rb"] else "(none yet)"
            common = (f"\n{OBJECTIVE_NOTE}\nAll tools only see the training window {training_start} .. {training_end}.\n"
                      f"{SCHEMA_NOTE}\nSCORE HISTORY:\n{history_text()}\nCURRENT MASTER RULEBOOK JSON: {cur_json}\n"
                      "Identical tool calls return cached results and do not count: plan your candidates, then test them.")
            gf_reset(); gs_reset()
            fund_task = Task(
                description=(f"Round {i}. Improve the FUNDAMENTAL part (fundamental.buy / fundamental.sell atoms) of the "
                             f"rulebook. Use explore_variable for each fundamental variable you consider (once each), "
                             f"then evaluate_rulebook on at least 2 complete candidate rulebooks (keep the current "
                             f"sentiment part; in round 1 use integration F_ONLY on both sides)." + common),
                expected_output="The best fundamental atoms as JSON, with the evaluate_rulebook numbers (objective, "
                                "edges, names) that support each atom, and the percentile rows they came from.",
                agent=gf, guardrail=gf_guard, guardrail_max_retries=3)
            sent_task = Task(
                description=(f"Round {i}. Improve the SENTIMENT part (sentiment.buy / sentiment.sell atoms, min_news) and "
                             f"study how it should be INTEGRATED with the fundamental part. Use explore_variable on "
                             f"avg_sentiment (once), then evaluate_rulebook on at least 2 complete candidate rulebooks; read "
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
                agent=refl, context=[fund_task, sent_task],
                guardrail=(rf_guard if S["rb"] is not None else None), guardrail_max_retries=3)
            curate_task = Task(
                description=(f"Round {i} of at most {max_rounds}. Write the new MASTER RULEBOOK as one JSON object in a "
                             f"```json block (schema below), keeping only deltas that raised the objective (or reverting "
                             f"to a better earlier rulebook from the score history). Fill 'rationale' with the economic "
                             f"mechanism of each part and the numbers that justify it: this rulebook's objective (from "
                             f"evaluate_rulebook), the fundamentals-only objective, the operator rows and interaction rows "
                             f"that chose the integration of each side. If sentiment does not add to the fundamental names "
                             f"on a side, say so."
                             + (f" The operator of each side must be the best valid row of the INTEGRATION OPERATORS "
                                f"table for your atoms (the code checks this); quote that row, the fundamentals-only "
                                f"objective (F_ONLY on both sides), and give a specific economic mechanism for each leg "
                                f"tied to the INTERACTION rows (no generic statements, no claims the tables do not show)."
                                if v7 else "")
                             + f" Fill 'provenance' with where each atom came from (explore_variable row / "
                             f"evaluate_rulebook result). The final rulebook must have been evaluated with "
                             f"evaluate_rulebook exactly as written, and each side must select >= {MIN_NAMES} names per "
                             f"month on average and >= 1 every month. After the JSON block, write exactly one line "
                             f"'DECISION: CONTINUE' or 'DECISION: STOP' (STOP takes effect from round {min_rounds})." + common),
                expected_output="A ```json block with the complete master rulebook, then DECISION: CONTINUE or DECISION: STOP.",
                agent=cur, context=[reflect_task], guardrail=curator_guard, guardrail_max_retries=4)
            tasks = [fund_task, sent_task, reflect_task, curate_task]
            out = str(Crew(agents=[gf, gs, refl, cur], tasks=tasks, process=Process.sequential, verbose=False).kickoff())
            dec = decision(out)
            h = {"round": i, "decision": dec}
            try:
                rb = normalize(out)
                ev = evaluate(rb, training_start, training_end, S["Q"], full=False)
                S["rb"] = rb
                S["rulebooks"][i] = render(rb, ev, S["Q"])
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
            raise RuntimeError("v6: no round produced a valid rulebook")
        clean = [h for h in ok if not h["problems"]] or ok
        best = max(clean, key=lambda h: h["objective"])
        if best is not S["ace_history"][-1]:
            S["reverted_to_round"] = best["round"]
            print(f"    final rulebook: round {best['round']} ({best['objective']:+.4f})")
        return S["rulebooks"][best["round"]]

    ns["run_ace_loop"] = run_ace_loop
    ns["_v6"] = {"tools": T, "curator_guard": curator_guard, **({"v7_problems": v7_problems} if v7 else {})}
    return ns
