"""Benchmark (1), revised arm: the preprint pipeline plus the three fixes agreed on 2026-11-23.

The preprint code is executed unchanged (`paper_preprint_source`). This module patches only what each fix touches:

  anonymize      Every number in the prompt examples (BUY/SELL rule examples, the integration example, the sentiment
                 tool's docstring) becomes a placeholder X1, X2, ..., so the agents cannot copy thresholds.
  forward_tests  Each generator gets a backtest tool that reports how a candidate BUY/SELL rule did against one-month
                 forward returns over a date range (monthly averages, spread, t-stat, hit rate; aggregates only, no
                 tickers). A task guardrail rejects the generator's output until it has called its backtest tool at
                 least `min_tests` times in that ACE round. If it still has not after the retries, the output is
                 accepted and the shortfall is recorded in PIPELINE_STATE["guardrail_log"].
  date_gate      Every data tool requires an explicit date: no silent default to the decision date. Dates after the
                 phase cutoff (end of the training window in training, the decision date in evaluation) are refused,
                 and raw SQL runs on views truncated at the cutoff. The news text columns are also left out of the
                 views, so headlines are never sent to the LLM provider (RavenPack licence).

Everything else (agents, roles, backstories, task descriptions, 3 ACE iterations, 12-month window, zero-shot step,
max_iter, temperature) is the preprint's.
"""
from __future__ import annotations

import re
import sqlite3

import numpy as np
import pandas as pd

from .b1_ace_pipeline import MODEL, paper_preprint_source

ALL_FIXES = ("anonymize", "forward_tests", "date_gate")
TEXT_COLS = {"headline", "clean_headline"}
FUND_VARS = ("mve", "bm", "mom12m")
SENT_VARS = ("avg_sentiment", "news_count")
_NUM = re.compile(r"(>=|<=|>|<)\s*(-?\d+(?:\.\d+)?)")
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ---------------------------------------------------------------------------------------------------------------
# Fix 1: anonymize the thresholds in the prompt examples
# ---------------------------------------------------------------------------------------------------------------
def anonymize(text: str) -> str:
    """`bm > 1.15 AND news_count >= 5` -> `bm > X1 AND news_count >= X2` (numbered within each prompt)."""
    k = iter(range(1, 1000))
    return _NUM.sub(lambda m: f"{m.group(1)} X{next(k)}", text)


PLACEHOLDER_NOTE = ("\nX1, X2, ... are placeholders, not suggestions. Choose every threshold yourself from the results "
                    "of your own tool calls.\n")


# ---------------------------------------------------------------------------------------------------------------
# Tools (fixes 2 and 3)
# ---------------------------------------------------------------------------------------------------------------
def _ro(path: str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def _dates(arg: str | None, S: dict, gate: bool) -> tuple[list[str] | None, str | None]:
    """Parse 'YYYY-MM-DD' or 'YYYY-MM-DD to YYYY-MM-DD'. Returns (dates, error)."""
    if not arg or not str(arg).strip():
        if gate:
            return None, ("Error: a date is required (YYYY-MM-DD, or 'YYYY-MM-DD to YYYY-MM-DD'). "
                          "There is no default date.")
        arg = S["current_eval_date"]                                    # the preprint's behaviour
    parts = [p.strip() for p in str(arg).split(" to ")]
    if any(not _DAY.match(p) for p in parts):
        return None, f"Error: dates must look like YYYY-MM-DD; got {arg!r}."
    if gate and S.get("data_cutoff") and max(parts) > S["data_cutoff"]:
        return None, (f"DATE BLOCK: {max(parts)} is after the last date available in this phase ({S['data_cutoff']}). "
                      f"Use dates on or before {S['data_cutoff']}.")
    if gate and S.get("data_floor") and min(parts) < S["data_floor"]:          # v2 only (window lock)
        return None, (f"DATE BLOCK: {min(parts)} is before the first date available in this phase ({S['data_floor']}). "
                      f"Use dates from {S['data_floor']} to {S['data_cutoff']}.")
    return parts, None


def _gated_con(db: str, table: str, date_col: str, S: dict, drop: set[str] = frozenset()) -> sqlite3.Connection:
    """Read-only connection where `table` is a view of rows dated on or before the phase cutoff (and without `drop`)."""
    con = _ro(db)
    cols = [r[1] for r in con.execute(f"PRAGMA main.table_info({table})") if r[1] not in drop]
    if not S["allow_returns"]:
        cols = [c for c in cols if c != "ret_fwd_1"]
    sel = ", ".join(f'"{c}"' for c in cols)
    floor = f" AND {date_col} >= '{S['data_floor']}'" if S.get("data_floor") else ""     # v2 only (window lock)
    con.execute(f"CREATE TEMP VIEW {table} AS SELECT {sel} FROM main.{table} WHERE {date_col} <= '{S['data_cutoff']}'{floor}")
    return con


def _bad_sql(q: str) -> str | None:
    if re.search(r"\bmain\s*\.", q, re.I) or ";" in q.strip().rstrip(";"):
        return "Error: query the tables by name only (no schema prefix) and send a single statement."
    if not re.match(r"^\s*(select|with)\b", q, re.I):
        return "Error: only a single read-only SELECT / WITH query is allowed."
    return None


def _monthly_table(df: pd.DataFrame) -> str:
    """df: one row per (datadate, firm) with columns buy, sell (0/1) and ret_fwd_1. Aggregates only, no tickers."""
    rows = []
    for d, g in df.groupby("datadate"):
        u = g.ret_fwd_1.mean()
        rows.append({"month_end": d, "n_buy": int(g.buy.sum()), "n_sell": int(g.sell.sum()),
                     "ret_buy": g.ret_fwd_1[g.buy == 1].mean(), "ret_sell": g.ret_fwd_1[g.sell == 1].mean(),
                     "ret_universe": u})
    m = pd.DataFrame(rows)
    m["buy_minus_univ"] = m.ret_buy - m.ret_universe
    m["sell_minus_univ"] = m.ret_sell - m.ret_universe
    m["buy_minus_sell"] = m.ret_buy - m.ret_sell

    def stat(x: pd.Series) -> str:
        x = x.dropna()
        if len(x) < 2:
            return f"mean {x.mean():+.4f} (n={len(x)})" if len(x) else "n/a (side never fires)"
        t = x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) if x.std(ddof=1) > 0 else np.nan
        return f"mean {x.mean():+.4f}, t {t:+.2f}, positive in {int((x > 0).sum())}/{len(x)} months"

    out = [f"Months: {len(m)} ({m.month_end.min()} .. {m.month_end.max()}); returns are next-month returns.",
           f"Avg names per month: BUY {m.n_buy.mean():.1f}, SELL {m.n_sell.mean():.1f}, universe {len(df) / len(m):.0f}",
           f"BUY minus universe : {stat(m.buy_minus_univ)}",
           f"SELL minus universe: {stat(m.sell_minus_univ)}",
           f"BUY minus SELL     : {stat(m.buy_minus_sell)}",
           "", m.round(4).to_string(index=False)]
    return "\n".join(out)


def make_tools(ns: dict, fixes: tuple[str, ...]) -> dict:
    """Tool objects for the revised arm, built with the preprint's own `tool` decorator and rate limiter."""
    tool, rate_limit, S = ns["tool"], ns["rate_limit"], ns["PIPELINE_STATE"]
    gate = "date_gate" in fixes
    ex = (lambda s: anonymize(s)) if "anonymize" in fixes else (lambda s: s)
    T: dict = {}

    # --- raw SQL ------------------------------------------------------------------------------------------------
    def _raw(db, table, date_col, drop, q):
        if not S["allow_returns"] and "ret_fwd_1" in q.lower():
            return "SECURITY BLOCK: Access to 'ret_fwd_1' is strictly prohibited during evaluation."
        if gate and (err := _bad_sql(q)):
            return err
        try:
            con = _gated_con(db, table, date_col, S, drop) if gate else sqlite3.connect(db)
            df = pd.read_sql_query(q, con)
            con.close()
            if not S["allow_returns"] and "ret_fwd_1" in df.columns:
                df = df.drop(columns=["ret_fwd_1"])
            if df.empty:
                return "Query returned no results."
            return f"Query returned {len(df)} rows:\n\n" + df.head(5).to_string(index=False)
        except Exception as e:
            return f"Error executing query: {e}"

    gate_doc = (f" Only rows dated on or before the current phase's cutoff are visible." if gate else "")

    @tool("query_firm_database")
    @rate_limit
    def query_firm_database(sql_query: str) -> str:
        """Execute SQL queries on the firms database."""
        return _raw("firm_data.db", "firms", "datadate", set(), sql_query)

    @tool("query_sentiment_database")
    @rate_limit
    def query_sentiment_database(sql_query: str) -> str:
        """Execute SQL queries on the daily RavenPack sentiment database."""
        return _raw("sentiment_data.db", "ravenpack", "date", TEXT_COLS if gate else set(), sql_query)

    query_firm_database.description += gate_doc
    query_sentiment_database.description += gate_doc + (" Headline text is not available." if gate else "")

    # --- schemas -------------------------------------------------------------------------------------------------
    def _schema(db, table, drop):
        con = sqlite3.connect(db)
        cols = con.execute(f"PRAGMA table_info({table})").fetchall()
        con.close()
        s = f"Database: {db}\nTable: {table}\nColumns:\n"
        for c in cols:
            if (not S["allow_returns"] and c[1] == "ret_fwd_1") or c[1] in drop:
                continue
            s += f"  - {c[1]} ({c[2]})\n"
        if gate:
            s += f"Rows are visible up to {S['data_cutoff']} in this phase.\n"
        return s

    @tool("get_database_schema")
    @rate_limit
    def get_database_schema() -> str:
        """Get the schema of the firms database."""
        return _schema("firm_data.db", "firms", set())

    @tool("get_sentiment_schema")
    @rate_limit
    def get_sentiment_schema() -> str:
        """Get the schema of the sentiment database."""
        return _schema("sentiment_data.db", "ravenpack", TEXT_COLS if gate else set())

    # --- condition testers (same SQL as the preprint; the date is required under the gate) ------------------------
    @tool("test_complex_condition")
    @rate_limit
    def test_complex_condition(sql_condition: str, date: str = None) -> str:
        """Test complex conditions with AND/OR/NOT logic on fundamentals."""
        if "WHERE " in sql_condition.upper():
            sql_condition = sql_condition[sql_condition.upper().find("WHERE ") + 6:]
        elif "SELECT " in sql_condition.upper():
            return "Error: Pass ONLY the condition string. Do not pass a SELECT query."
        if not S["allow_returns"] and "ret_fwd_1" in sql_condition.lower():
            return "SECURITY BLOCK: You cannot use 'ret_fwd_1' during zero-shot evaluation."
        d, err = _dates(date, S, gate)
        if err:
            return err
        clause = f"datadate BETWEEN '{d[0]}' AND '{d[-1]}'" if len(d) > 1 else f"datadate = '{d[0]}'"
        try:
            conn = _ro("firm_data.db")
            n = pd.read_sql_query(f"SELECT COUNT(*) AS n_firms FROM firms WHERE {clause} AND ({sql_condition})", conn)["n_firms"].values[0]
            cols = "datadate, ticker, mve, bm, mom12m" if "ticker" in sql_condition else "*"
            sample = pd.read_sql_query(f"SELECT {cols} FROM firms WHERE {clause} AND ({sql_condition}) LIMIT 5", conn)
            conn.close()
            if not S["allow_returns"] and "ret_fwd_1" in sample.columns:
                sample = sample.drop(columns=["ret_fwd_1"])
            res = f"Condition Test at {' to '.join(d)}:\nFirms meeting condition: {n:,}\n\n"
            return res + (sample.to_string(index=False) if not sample.empty else "(No firms meet this condition)")
        except Exception as e:
            return f"Error testing condition: {e}"

    @tool("test_sentiment_condition")
    @rate_limit
    def test_sentiment_condition(sql_condition: str, eval_date: str = None) -> str:
        """
        Test sentiment conditions on the RavenPack dataset.
        Pass ONLY the condition (e.g., 'avg_sentiment > 0.5 AND news_count > 5').
        Automatically aggregates the trailing 30 days prior to the eval_date.
        """
        if "WHERE " in sql_condition.upper():
            sql_condition = sql_condition[sql_condition.upper().find("WHERE ") + 6:]
        if not S["allow_returns"] and "ret_fwd_1" in sql_condition.lower():
            return "SECURITY BLOCK: You cannot use 'ret_fwd_1' during zero-shot evaluation."
        d, err = _dates(eval_date, S, gate)
        if err:
            return err
        if len(d) > 1:
            return "Error: pass a single eval_date; the tool aggregates the 30 days before it."
        end = pd.Timestamp(d[0])
        try:
            conn = _ro("sentiment_data.db")
            df = pd.read_sql_query(f"""
                SELECT ticker, AVG(event_sentiment_score) AS avg_sentiment, COUNT(*) AS news_count
                FROM ravenpack WHERE date BETWEEN '{(end - pd.Timedelta(days=30)):%Y-%m-%d}' AND '{end:%Y-%m-%d}'
                GROUP BY ticker HAVING ({sql_condition})""", conn)
            conn.close()
            res = f"Sentiment Condition Test (Trailing 30 days ending {d[0]}):\nFirms meeting condition: {len(df):,}\n\n"
            return res + (df.head(5).to_string(index=False) if not df.empty else "(No firms meet this condition)")
        except Exception as e:
            return f"Error testing sentiment condition: {e}"

    test_sentiment_condition.description = ex(test_sentiment_condition.description)
    if gate:
        test_complex_condition.description += " The date argument is required ('YYYY-MM-DD' or 'YYYY-MM-DD to YYYY-MM-DD')."
        test_sentiment_condition.description += " The eval_date argument is required (YYYY-MM-DD)."

    T.update(query_firm_database=query_firm_database, query_sentiment_database=query_sentiment_database,
             get_database_schema=get_database_schema, get_sentiment_schema=get_sentiment_schema,
             test_complex_condition=test_complex_condition, test_sentiment_condition=test_sentiment_condition)

    # --- fix 2: forward-return backtests (aggregates only) --------------------------------------------------------
    if "forward_tests" in fixes:
        def _window(start_date, end_date):
            d, err = _dates(f"{start_date} to {end_date}", S, True)       # dates always required here
            if err:
                return None, err
            if not S["allow_returns"]:
                return None, "SECURITY BLOCK: forward returns are not available during zero-shot evaluation."
            return d, None

        def _check_vars(cond, allowed):
            names = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", cond)) - {"AND", "OR", "NOT", "and", "or", "not", "abs", "ABS"}
            bad = sorted(names - set(allowed))
            return f"Error: unknown variable(s) {bad}; use only {list(allowed)}." if bad else None

        def _apply(frame: pd.DataFrame, buy: str, sell: str) -> pd.DataFrame:
            con = sqlite3.connect(":memory:")
            frame.to_sql("x", con, index=False)
            out = pd.read_sql_query(f"SELECT datadate, ret_fwd_1, CASE WHEN ({buy}) THEN 1 ELSE 0 END AS buy, "
                                    f"CASE WHEN ({sell}) THEN 1 ELSE 0 END AS sell FROM x", con)
            con.close()
            return out

        @tool("backtest_fundamental_rule")
        @rate_limit
        def backtest_fundamental_rule(buy_condition: str, sell_condition: str, start_date: str, end_date: str) -> str:
            """Backtest a candidate BUY/SELL rule on mve, bm, mom12m against one-month forward returns (ret_fwd_1).
            For every month-end between start_date and end_date (YYYY-MM-DD), the rule is applied to that month's
            S&P 500 cross-section and the next-month returns of the BUY names, SELL names and the whole universe are
            averaged. Reports monthly averages, BUY-minus-universe, SELL-minus-universe and BUY-minus-SELL spreads with
            t-statistics and hit rates. Pass only conditions, e.g. buy_condition='bm > X1 AND mom12m > X2'."""
            d, err = _window(start_date, end_date)
            if err:
                return err
            for c in (buy_condition, sell_condition):
                if (e := _check_vars(c, FUND_VARS)):
                    return e
            try:
                con = _ro("firm_data.db")
                f = pd.read_sql_query("SELECT datadate, mve, bm, mom12m, ret_fwd_1 FROM firms "
                                      "WHERE datadate BETWEEN ? AND ? AND ret_fwd_1 IS NOT NULL", con, params=d)
                con.close()
                if f.empty:
                    return "No month-ends in that range."
                res = _monthly_table(_apply(f, buy_condition, sell_condition))
                S["backtests"]["backtest_fundamental_rule"] += 1
                return "Fundamental rule backtest\n" + res
            except Exception as e:
                return f"Error in backtest: {e}"

        @tool("backtest_sentiment_rule")
        @rate_limit
        def backtest_sentiment_rule(buy_condition: str, sell_condition: str, start_date: str, end_date: str) -> str:
            """Backtest a candidate BUY/SELL rule on avg_sentiment and news_count against one-month forward returns.
            For every month-end between start_date and end_date (YYYY-MM-DD), avg_sentiment and news_count are
            aggregated over the trailing 30 days per ticker (as in test_sentiment_condition; firms with no news have
            news_count = 0 and no avg_sentiment), the rule is applied to the S&P 500 cross-section, and the next-month
            returns of the BUY names, SELL names and the whole universe are averaged. Reports monthly averages,
            spreads, t-statistics and hit rates. Pass only conditions, e.g. buy_condition='avg_sentiment > X1 AND news_count >= X2'."""
            d, err = _window(start_date, end_date)
            if err:
                return err
            for c in (buy_condition, sell_condition):
                if (e := _check_vars(c, SENT_VARS)):
                    return e
            try:
                fc = _ro("firm_data.db")
                f = pd.read_sql_query("SELECT datadate, ticker, ret_fwd_1 FROM firms "
                                      "WHERE datadate BETWEEN ? AND ? AND ret_fwd_1 IS NOT NULL", fc, params=d)
                fc.close()
                if f.empty:
                    return "No month-ends in that range."
                lo = (pd.Timestamp(f.datadate.min()) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
                sc = _ro("sentiment_data.db")
                n = pd.read_sql_query("SELECT date, ticker, event_sentiment_score FROM ravenpack WHERE date BETWEEN ? AND ?",
                                      sc, params=[lo, d[-1]])
                sc.close()
                n["date"] = pd.to_datetime(n.date)
                parts = []
                for t, g in f.groupby("datadate"):
                    end = pd.Timestamp(t)
                    w = n[(n.date >= end - pd.Timedelta(days=30)) & (n.date <= end)]
                    a = w.groupby("ticker").event_sentiment_score.agg(avg_sentiment="mean", news_count="size").reset_index()
                    g = g.merge(a, on="ticker", how="left")
                    g["news_count"] = g.news_count.fillna(0).astype(int)
                    parts.append(g)
                x = pd.concat(parts)[["datadate", "avg_sentiment", "news_count", "ret_fwd_1"]]
                res = _monthly_table(_apply(x, buy_condition, sell_condition))
                S["backtests"]["backtest_sentiment_rule"] += 1
                return "Sentiment rule backtest\n" + res
            except Exception as e:
                return f"Error in backtest: {e}"

        T.update(backtest_fundamental_rule=backtest_fundamental_rule, backtest_sentiment_rule=backtest_sentiment_rule)

    return T


# ---------------------------------------------------------------------------------------------------------------
# Assemble the revised namespace
# ---------------------------------------------------------------------------------------------------------------
REQUIRED = {"Fundamental Quant Developer": "backtest_fundamental_rule",
            "Alternative Data Quant Developer": "backtest_sentiment_rule"}


def revised_namespace(model: str = MODEL, calls_per_minute: int = 60, fixes: tuple[str, ...] = ALL_FIXES,
                      min_tests: int = 3, guardrail_retries: int = 2) -> dict:
    """Execute the preprint code, then apply `fixes`. Returns the namespace (run_ace_loop, generate_zero_shot_signals, ...)."""
    unknown = set(fixes) - set(ALL_FIXES)
    assert not unknown, f"unknown fixes {unknown}"
    ns: dict = {}
    exec(paper_preprint_source(model, calls_per_minute), ns)
    S = ns["PIPELINE_STATE"]
    S.update(data_cutoff=None, fixes=list(fixes), min_tests=min_tests,
             backtests={v: 0 for v in REQUIRED.values()}, guardrail_log=[])

    if "anonymize" in fixes:
        for k in ("QUANT_EXPECTED_OUTPUT", "SENTIMENT_EXPECTED_OUTPUT", "INTEGRATED_EXPECTED_OUTPUT"):
            assert _NUM.search(ns[k]), f"{k} has no numeric examples any more; revisit fix 1"
            ns[k] = anonymize(ns[k]) + PLACEHOLDER_NOTE

    T = make_tools(ns, fixes)
    agents = {a.role: a for a in (ns[n] for n in ("fundamentals_generator", "sentiment_generator", "evaluation_agent"))}
    for role, a in agents.items():
        names = [t.name for t in a.tools]
        a.tools = [T[n] for n in names]                       # same tool names, revised implementations
    if "forward_tests" in fixes:
        for role, name in REQUIRED.items():
            agents[role].tools = agents[role].tools + [T[name]]

        OrigTask = ns["Task"]

        def Task(**kw):                                     # run_ace_loop builds its tasks through this name
            role = getattr(kw.get("agent"), "role", None)
            if role in REQUIRED:
                name = REQUIRED[role]
                S["backtests"][name] = 0                    # new ACE round: count from zero
                kw["description"] += (
                    f"\nREQUIREMENT: before you propose rules, call {name} at least {min_tests} times on candidate "
                    f"BUY/SELL rules over the training window, compare the results, and choose the final thresholds "
                    f"from them. Report the backtest results that support the rule you propose.")
                attempts = {"n": 0}

                def guard(output, _name=name, _role=role, _att=attempts):
                    _att["n"] += 1
                    k = S["backtests"][_name]
                    if k >= min_tests:
                        return True, output
                    if _att["n"] > guardrail_retries:      # give up gracefully; record the shortfall
                        S["guardrail_log"].append({"role": _role, "tool": _name, "calls": k, "accepted": "after retries"})
                        return True, output
                    S["guardrail_log"].append({"role": _role, "tool": _name, "calls": k, "accepted": False})
                    return False, (f"Rejected: you called {_name} {k} time(s) in this round; at least {min_tests} are "
                                   f"required. Backtest your candidate BUY and SELL rules over the training window "
                                   f"with {_name}, compare them, and choose thresholds from those results.")
                kw.update(guardrail=guard, guardrail_max_retries=guardrail_retries + 1)
            return OrigTask(**kw)

        ns["Task"] = Task
    return ns
