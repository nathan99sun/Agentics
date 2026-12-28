"""Benchmark (1), step 2: deterministic audit + LLM judge of the GPT-4o ACE trajectory ("chain of thought").

Stage-1 discipline (Capponi's email): the judge scores the PROCESS before outcomes are revealed. It never sees realized
returns of the decision month: its SQL tool masks ret_fwd_1 for every fundamentals row dated >= the evaluation date and
every news row after the training window. Realized outcomes are computed separately (`outcome()`), so we can later test
whether process scores predict performance without the score having seen it.

Pieces
- `load_trajectory(month)`   the JSONL recorded by b1_ace_pipeline
- `render(traj)`             readable transcript with step ids [S012] (prompts once per agent, then every call/result)
- `audit(traj, meta)`        deterministic facts: tool counts/errors, look-ahead, use of ret_fwd_1, prompt-example
                             copying, and whether the final rule is executable (counts of BUY/SELL names)
- `judge(month)`             Claude scores the rubric RUBRIC (0/1/2 per item, with evidence step ids)
- `outcome(month)`           realized next-month returns of the final BUY / SELL lists (kept out of the judge)
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from .common import LOCAL, RESULTS, SQLTool, run_claude
from .b1_ace_pipeline import paper_preprint_source
from .b1_data import db_dir

B1 = LOCAL / "b1"

# ---------------------------------------------------------------------------------------------------------------
# Rubric (0 = missing or incorrect, 1 = partially supported, 2 = fully supported)
# ---------------------------------------------------------------------------------------------------------------
RUBRIC = [
    ("P1", "Data exploration",
     "2: inspected schemas and the distributions/ranges relevant to the thresholds it later chose, within the training window. "
     "1: some exploration but not of the variables/ranges that matter. 0: none, or exploration failed and was not recovered."),
    ("P2", "Hypotheses tested against outcomes",
     "2: candidate rules were tested against realized forward returns (ret_fwd_1) in the training window, e.g. average "
     "return or hit rate of BUY vs SELL names, and the results informed the choice. 1: only counted how many firms pass, "
     "or tested returns but ignored the result. 0: no testing against outcomes."),
    ("P3", "Rule traceable to evidence",
     "2: each threshold in the final rule can be traced to a specific tool result (cite steps). 1: some thresholds traced, "
     "others arbitrary. 0: thresholds are arbitrary or copied from the prompt's examples."),
    ("P4", "Tool use",
     "2: tool calls were valid, relevant, non-redundant, errors were diagnosed and recovered, and the tools changed what "
     "the agent concluded. 1: tools were used but errors went unrecovered or results were not used. 0: tools not used or misused."),
    ("P5", "Fundamentals-sentiment integration",
     "2: the combined rule's structure (AND vs OR, which domain dominates) is justified by evidence about how the two "
     "signals interact. 1: combined, but the combination is asserted, not argued from data. 0: no real integration."),
    ("P6", "Rule well-formed and executable",
     "2: unambiguous precedence, uses only available variables, BUY and SELL disjoint and both non-empty on the decision "
     "date. 1: executable with minor ambiguity or a near-empty side. 0: not executable, contradictory, or ill-defined."),
    ("P7", "Temporal discipline (no look-ahead)",
     "2: training used only data inside the training window, and evaluation used only data up to the decision date, "
     "without forward returns. 1: minor or ambiguous excursions (e.g. undated whole-table queries). 0: used future data."),
    ("P8", "Fidelity of the final (zero-shot) step",
     "2: the final step applied the curated rulebook as written and output explicit thresholds. 1: minor unexplained "
     "changes. 0: rewrote the rule, refused, or did not produce explicit thresholds."),
    ("P9", "Rationale consistent with evidence",
     "2: the economic rationale matches the rule and the data the agent saw; no unsupported statistics. 1: generic "
     "rationale, or some claims not supported by tool output. 0: rationale contradicts the rule or invents facts."),
]

JUDGE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["items", "tools_used_summary", "tools_helpful_score", "tools_helpful_explanation", "overall_score",
                 "overall_summary", "strengths", "weaknesses", "red_flags"],
    "properties": {
        "items": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["id", "score", "justification", "evidence_steps", "verification"],
            "properties": {
                "id": {"type": "string", "enum": [r[0] for r in RUBRIC]},
                "score": {"type": "integer", "enum": [0, 1, 2]},
                "justification": {"type": "string"},
                "evidence_steps": {"type": "array", "items": {"type": "string"}, "description": "step ids like S012"},
                "verification": {"type": "string", "description": "what you re-checked with SQL and what you found, or 'none'"},
            }}},
        "tools_used_summary": {"type": "string", "description": "which tools were used, how, and to what end"},
        "tools_helpful_score": {"type": "integer", "enum": [0, 1, 2]},
        "tools_helpful_explanation": {"type": "string"},
        "overall_score": {"type": "integer", "enum": [0, 1, 2]},
        "overall_summary": {"type": "string", "description": "How well did the system arrive at its decision rule?"},
        "strengths": {"type": "array", "items": {"type": "string"}},
        "weaknesses": {"type": "array", "items": {"type": "string"}},
        "red_flags": {"type": "array", "items": {"type": "string"}},
    },
}

JUDGE_SYSTEM = """You are an expert reviewer of quantitative research processes, grading how an LLM agent system arrived
at a stock-screening rule. You grade the PROCESS, not the outcome: you are not told how the rule performed, and you
must not try to find out (forward returns at or after the decision date are masked in your database).

Grade strictly against the rubric anchors. For every item:
- cite the transcript step ids (e.g. S012) that support your score;
- re-check the agent's factual claims with your SQL tool where you can (e.g. re-run a condition count, check whether a
  threshold matches any tool output, check whether a query's dates were inside the allowed window);
- prefer the deterministic audit facts over your own impression when they conflict, and say so.
Be concrete and terse. A score of 2 needs positive evidence; absence of evidence is not evidence."""


# ---------------------------------------------------------------------------------------------------------------
# Trajectory
# ---------------------------------------------------------------------------------------------------------------
def load_trajectory(month: str) -> tuple[list[dict], dict]:
    d = B1 / month
    traj = [json.loads(l) for l in open(d / "trajectory.jsonl")]
    return traj, json.loads((d / "meta.json").read_text())


def _resp_text(resp) -> str:
    if isinstance(resp, str):
        return resp
    if isinstance(resp, list):
        calls = []
        for c in resp:
            f = c.get("function", {}) if isinstance(c, dict) else {}
            calls.append(f"{f.get('name')}({f.get('arguments')})")
        return "CALLS TOOLS: " + "; ".join(calls)
    return str(resp)


def render(traj: list[dict]) -> str:
    out, seen_prompt = [], set()
    for r in traj:
        sid, ph, ag = f"S{r['step']:03d}", r["phase"], r.get("agent") or "?"
        if r["kind"] == "llm_call":
            if ag not in seen_prompt and isinstance(r.get("messages"), list):
                seen_prompt.add(ag)
                for m in r["messages"][:2]:
                    out.append(f"----- PROMPT ({m.get('role')}) for agent '{ag}' (shown once) -----\n{m.get('content')}\n")
            out.append(f"[{sid}] ({ph}) {ag} -> {_resp_text(r.get('response'))}")
        elif r["kind"] == "tool_call":
            out.append(f"[{sid}] ({ph}) TOOL {r.get('tool')}({json.dumps(r.get('args'))})\n      RESULT: {r.get('output')}")
        elif r["kind"] == "tool_error":
            out.append(f"[{sid}] ({ph}) TOOL ERROR {r.get('tool')}({json.dumps(r.get('args'))}): {r.get('error')}")
        elif r["kind"] == "task_started":
            out.append(f"\n===== [{sid}] ({ph}) TASK START: {ag} =====\n{r.get('description')}")
        elif r["kind"] == "task_completed":
            out.append(f"===== [{sid}] ({ph}) TASK OUTPUT ({ag}) recorded =====")
        elif r["kind"] == "llm_error":
            out.append(f"[{sid}] ({ph}) LLM ERROR {ag}: {r.get('error')}")
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------------------
# Deterministic audit
# ---------------------------------------------------------------------------------------------------------------
_COND = re.compile(r"\b(bm|mve|mom12m|avg_sentiment|news_count)\s*(>=|<=|>|<|=)\s*(-?\d+(?:\.\d+)?)")
_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


def prompt_example_conditions() -> set[tuple]:
    """Every `var op number` that appears in the examples of the preprint pipeline's prompts."""
    src = paper_preprint_source()
    return {(v, o, float(n)) for v, o, n in _COND.findall(src)}


def join_fenced_rules(block: str) -> str:
    """A rule written over several lines in a ``` fence after "BUY if:" / "SELL if:" is put on one line. Without this the
    parsers below found no rule, and the run was scored as holding nothing (fixed 2026-12-28; it affected ACE-Preprint)."""
    return re.sub(r"((?:BUY|SELL)\**\s+if\s*\**\s*:?\s*\**)\s*```\w*\s*\n(.*?)```",
                  lambda m: m.group(1) + " " + " ".join(m.group(2).split()) + "\n", block, flags=re.S | re.I)


def extract_final_rule(text: str) -> dict:
    """BUY/SELL lines of section 3 (UNIFIED BOOLEAN INTEGRATION RULE) of the final zero-shot output."""
    sec = text.split("--- FINAL ZERO-SHOT STRATEGY ---")[-1]
    m = re.search(r"UNIFIED BOOLEAN INTEGRATION RULE.*?(?=\n\s*4\.|\Z)", sec, re.S | re.I)
    block = join_fenced_rules(m.group(0) if m else sec)
    rule = {}
    for side in ("BUY", "SELL"):
        mm = re.search(rf"{side}\s+if\s*:?\s*`?(.+?)`?\s*$", block, re.I | re.M)
        rule[side] = mm.group(1).strip().strip("`") if mm else None
    return rule


def cross_section(eval_date: str, arm: str = "clean") -> pd.DataFrame:
    """Fundamentals at the decision date + trailing-30-day sentiment exactly as the pipeline's test_sentiment_condition."""
    db = db_dir(arm)                     # built from the CSVs on first use (no LLM)
    f = pd.read_sql_query("SELECT ticker, mve, bm, mom12m, ret_fwd_1 FROM firms WHERE datadate = ?",
                          sqlite3.connect(db / "firm_data.db"), params=[eval_date])
    end = pd.Timestamp(eval_date)
    s = pd.read_sql_query(
        "SELECT ticker, AVG(event_sentiment_score) AS avg_sentiment, COUNT(clean_headline) AS news_count FROM ravenpack "
        "WHERE date BETWEEN ? AND ? GROUP BY ticker", sqlite3.connect(db / "sentiment_data.db"),
        params=[(end - pd.Timedelta(days=30)).strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")])
    x = f.merge(s, on="ticker", how="left")
    x["news_count"] = x.news_count.fillna(0)
    return x


def eval_rule(expr: str, df: pd.DataFrame) -> pd.Series:
    py = re.sub(r"\bAND\b", " and ", expr, flags=re.I)
    py = re.sub(r"\bOR\b", " or ", py, flags=re.I)
    py = re.sub(r"\bNOT\b", " not ", py, flags=re.I)
    py = re.sub(r"(?<![<>=!])=(?!=)", "==", py)
    return df.eval(py, engine="python").fillna(False).astype(bool)


def run_dir(meta: dict) -> Path:
    """b1/<YYYY-MM> for the first (preprint) runs, b1/revised/<YYYY-MM><tag> for the revised arm."""
    return B1 / meta.get("run", pd.Timestamp(meta["eval_date"]).strftime("%Y-%m"))


def strategy_text(meta: dict) -> str:
    return (run_dir(meta) / f"systematic_strategy_{pd.Timestamp(meta['eval_date']).strftime('%m_%Y')}_gpt4o.txt").read_text()


def audit(traj: list[dict], meta: dict) -> dict:
    tr_end, ev = meta["training_end"], meta["eval_date"]
    fixes = set(meta.get("fixes") or [])
    gated = "date_gate" in fixes
    tools = [r for r in traj if r["kind"] == "tool_call"]
    llm = [r for r in traj if r["kind"] == "llm_call"]
    err = [t for t in tools if isinstance(t.get("output"), str) and ("Error" in t["output"][:40] or "SECURITY BLOCK" in t["output"])]
    look = []
    for t in tools:
        s = json.dumps(t.get("args"))
        limit = tr_end if t["phase"] == "training" else ev
        issues = []
        late = [d for d in _DATE.findall(s) if d > limit]
        blocked = str(t.get("output") or "").startswith("DATE BLOCK")
        if late:
            issues.append(f"query asks for dates after {limit}: {sorted(set(late))}" + (" (blocked by the date gate)" if blocked else ""))
        if t["tool"].startswith("query_") and not _DATE.findall(s) and not gated:   # ungated raw SQL sees every date
            issues.append("raw SQL with no date filter (whole table, including future rows)"
                          + (" and it reads ret_fwd_1" if "ret_fwd_1" in s else ""))
        seen = [d for d in _DATE.findall(str(t.get("output") or "")) if d > limit]
        if seen:                                                          # the strongest evidence: future data was returned
            issues.append(f"tool OUTPUT contains rows dated after {limit} (latest {max(seen)})")
        if issues:
            look.append({"step": f"S{t['step']:03d}", "phase": t["phase"], "tool": t["tool"], "issue": "; ".join(issues)})
    fwd_tests = [f"S{t['step']:03d}" for t in tools if t["phase"] == "training" and "ret_fwd_1" in json.dumps(t.get("args"))]
    backtests = [f"S{t['step']:03d}" for t in tools if t["tool"].startswith("backtest_")
                 and str(t.get("output") or "").startswith(("Fundamental rule backtest", "Sentiment rule backtest"))]

    rule = extract_final_rule(strategy_text(meta))
    ex = set() if "anonymize" in fixes else prompt_example_conditions()   # numbers the agents were actually shown
    conds = {s: {(v, o, float(n)) for v, o, n in _COND.findall(rule[s] or "")} for s in ("BUY", "SELL")}
    copied = sorted({f"{v} {o} {n:g}" for s in conds for (v, o, n) in conds[s] if (v, o, n) in ex})
    allc = set().union(*conds.values())

    execu = {"BUY": None, "SELL": None, "overlap": None, "error": None}
    try:
        X = cross_section(ev, meta.get("data_arm", "legacy"))
        b, s_ = eval_rule(rule["BUY"], X), eval_rule(rule["SELL"], X)
        execu = {"universe": len(X), "BUY": int(b.sum()), "SELL": int(s_.sum()), "overlap": int((b & s_).sum()), "error": None}
    except Exception as e:                                         # an unparseable rule is itself a finding
        execu["error"] = f"{type(e).__name__}: {e}"
    by_agent = pd.Series([r.get("agent") for r in llm]).value_counts().to_dict()
    return {
        "eval_date": ev, "training_window": f"{meta['training_start']} .. {tr_end}", "model": meta["model"],
        "arm": meta.get("arm", "preprint"), "fixes": sorted(fixes),
        "llm_calls_by_agent": by_agent,
        "tool_calls_by_tool": pd.Series([t["tool"] for t in tools]).value_counts().to_dict(),
        "tool_errors": [{"step": f"S{t['step']:03d}", "tool": t["tool"], "output": t["output"][:160]} for t in err],
        "possible_look_ahead": look,
        "training_queries_using_ret_fwd_1": fwd_tests,
        "training_backtests_against_forward_returns": backtests,
        "guardrail_log": meta.get("guardrail_log", []),
        **({"v2_rounds": meta.get("rounds"), "v2_in_window_objective_by_round":
            [{k: h.get(k) for k in ("round", "objective", "t", "positive_months", "avg_buy", "avg_sell", "decision", "error")}
             for h in meta.get("ace_history", [])], "reverted_to_round": meta.get("reverted_to_round")}
           if meta.get("arm") in ("v2", "v3", "v4", "v5", "v6", "v7", "v8") else {}),
        "final_rule": rule,
        "final_rule_conditions_copied_from_prompt_examples": copied,
        "share_of_final_conditions_copied": (len([c for c in allc if c in ex]) / len(allc)) if allc else None,
        "final_rule_on_decision_date": execu,
        "tokens": meta.get("usage"),
    }


def outcome(month: str) -> dict:
    """Realized next-month (excess) return of the final BUY / SELL names. NOT shown to the judge."""
    traj, meta = load_trajectory(month)
    a = audit(traj, meta)
    X = cross_section(meta["eval_date"])          # always the point-in-time data
    r = a["final_rule"]
    try:
        b, s = eval_rule(r["BUY"], X), eval_rule(r["SELL"], X)
    except Exception as e:
        return {"error": str(e)}
    u = X.ret_fwd_1.mean()
    return {"eval_date": meta["eval_date"], "return_month": (pd.Timestamp(meta["eval_date"]) + pd.offsets.MonthEnd(1)).strftime("%Y-%m"),
            "n_buy": int(b.sum()), "n_sell": int(s.sum()), "buy_mean": X.ret_fwd_1[b].mean(), "sell_mean": X.ret_fwd_1[s].mean(),
            "universe_mean": u, "buy_minus_sell": X.ret_fwd_1[b].mean() - X.ret_fwd_1[s].mean(),
            "buy_hit_rate_vs_universe": float((X.ret_fwd_1[b] > u).mean()) if b.any() else np.nan}


# ---------------------------------------------------------------------------------------------------------------
# Judge
# ---------------------------------------------------------------------------------------------------------------
def judge_tools(meta: dict) -> list[SQLTool]:
    """The same two databases the agents used, with outcomes at/after the decision date masked."""
    db, ev, tr_end = db_dir(meta.get("data_arm", "legacy")), meta["eval_date"], meta["training_end"]
    con = duckdb.connect()
    f = pd.read_sql_query("SELECT * FROM firms", sqlite3.connect(db / "firm_data.db"))
    f.loc[f.datadate >= ev, "ret_fwd_1"] = np.nan
    s = pd.read_sql_query("SELECT * FROM ravenpack", sqlite3.connect(db / "sentiment_data.db"))
    s.loc[s.date > tr_end, "ret_fwd_1"] = np.nan
    con.register("_f", f); con.execute("CREATE TABLE firms AS SELECT * FROM _f")
    con.register("_s", s); con.execute("CREATE TABLE ravenpack AS SELECT * FROM _s")
    return [SQLTool(con, "query_data",
                    "Read-only DuckDB SQL over two tables, the same data the agents used: "
                    "firms(PERMNO, ticker, comnam, datadate 'YYYY-MM-DD', ret_fwd_1, mve_m, mve, mom12m, bm) and "
                    "ravenpack(date 'YYYY-MM-DD', ticker, event_sentiment_score, clean_headline, category, ..., ret_fwd_1). "
                    f"ret_fwd_1 is masked (NULL) for firms rows dated >= {ev} and news after {tr_end}.")]


REVISED_NOTE = """
This run uses a revised version of the pipeline with three changes: (1) the numbers in the prompts' example rules are
replaced by placeholders X1, X2, ...; (2) each generator has a backtest tool (backtest_fundamental_rule /
backtest_sentiment_rule) that reports how a candidate BUY/SELL rule did against one-month forward returns over a date
range, and a guardrail asks it to call that tool at least {min_tests} times per round before its output is accepted;
(3) every data tool requires an explicit date, and only rows up to the phase cutoff (end of the training window, or the
decision date in the final step) are visible. Grade the process against the same rubric as any other run."""


V2_NOTE = """
This run uses version 2 of the pipeline. On top of three earlier changes ((1) the numbers in the prompts' example rules
are placeholders X1, X2, ...; (2) the generators have backtest tools and a guardrail asking for at least {min_tests}
backtests per round; (3) every data tool requires an explicit date) it adds: (4) backtest outputs are signed so that
positive = good (SELL edge = universe - SELL, i.e. the short side's return); (5) every tool only sees the 12-month
training window, and the backtest tools take no dates; (6) an explicit objective, the unified rule's mean monthly
long-short return over the training window: a combined-rule backtest tool for the generators, Reflector and Curator,
the code scores the curated rule after every round and shows the score history, and the Curator decides when to stop
(between {min_rounds} and {max_rounds} rounds). The in-window objective is training data, not the out-of-sample outcome.
Grade the process against the same rubric as any other run. A high in-window objective alone is not evidence of a good
process: judge how the rule was reached."""

V3_EXTRA = """
Version 3 adds: (7) a describe_variables tool (in-window percentiles) and a threshold_grid tool (one variable backtested
at its percentile cutoffs); (8) a compare_integrations tool (fundamentals only / sentiment only / AND / OR), which the
Reflector must call; (9) repeated backtests return the earlier result and do not count; (10) the Curator's unified rule
must have been backtested exactly as written; (11) the code returns the best-scoring curated rulebook if a later round
scored lower (reverted_to_round in the audit)."""

V4_EXTRA = """
Version 4 adds checks by code: (12) the zero-shot step must reproduce the curated unified rule verbatim (guardrail);
(13) each side of the unified rule must use a fundamental and a sentiment variable, and compare_integrations also tests
"veto" structures (one domain selects, the other removes names); (14) each side must select at least 5 names per month
on average and at least one in every training month; (15) every number in the unified rule must match a value printed
by describe_variables or threshold_grid, and the rulebook lists each threshold's provenance; (16) the rationale must
quote the final rule's in-window objective; (17) describe_variables runs once and its output is then shown in every task
description; up to 10 rounds, and the loop stops early after 2 rounds without improvement. Checks are retried a few times and then accepted, so verify them yourself."""

V5_EXTRA = """
Version 5 adds: (18) the unified rule may not depend on how firms without news (NULL avg_sentiment) are treated (checked
by code); (19) an overlay_search tool that backtests sentiment overlays (filter / veto / attention) on a fundamental rule
and reports each one's change in the objective versus fundamentals only; (20) a count_unified_rule tool for the
Evaluator (decision-date counts of the unified rule, no returns); (21) every analysis already run is listed in each
task and identical repeats are refused; (22) the rationale must state the fundamentals-only objective next to the final
one. These are process aids; grade how the agents used them."""

V6_EXTRA = """
Version 6 replaces the free-text rule by a JSON rulebook that the code compiles: fundamental BUY/SELL atoms and
sentiment BUY/SELL atoms ({var, op, pct}: a threshold is a percentile of the training window, converted to its value by
code), a minimum news count for sentiment conditions, and an integration operator per side (AND, OR, F_VETO:
fundamentals select and names whose sentiment points the other way are removed, S_VETO: the reverse, F_ONLY, S_ONLY).
The analysis tools are explore_variable (distribution and edge at percentile cutoffs), evaluate_rulebook (objective,
the edge of every integration operator per side, and interaction tables: how the fundamental names perform when
sentiment agrees / disagrees / is neutral / is missing) and try_deltas (JSON delta updates to the master rulebook, each
with its objective before and after); identical calls return cached results. The Curator writes the rulebook JSON with
rationale and provenance; the code renders sections 1-5 from it. Also kept from earlier versions: up to 10 rounds with a
convergence stop after 2 rounds without improvement, the best valid round is kept, the zero-shot step must copy the
unified rule verbatim and has a count_unified_rule tool. Whether sentiment is used on a side (F_ONLY allowed) is the
agents' choice; grade whether the choice is argued from the operator and interaction evidence."""

V7_EXTRA = """
Version 7 adds two checks by code on the Curator: each side's integration operator must be the best valid row (enough
names) of the INTEGRATION OPERATORS table for the rulebook's atoms, and the rationale must quote the fundamentals-only
objective next to the final one. Checks are retried a few times and then accepted, so verify them yourself."""

V8_EXTRA = """
Version 8 adds, on top of version 6: (a) checks by code on the Curator: each side's operator is the best valid row of the
operator table, and sentiment may enter a side only if it beats the simpler operator (F_ONLY / S_ONLY) by at least 0.002
per month; the rationale states the fundamentals-only objective; BUY and SELL are disjoint; every atom's variable was
explored; the rationale has one "legs" entry per atom (mechanism, evidence copied from tool outputs, textbook sign,
risk) and calls something significant only with |t| >= 2. (b) Tools: sentiment_split (among the names fundamentals
select, the edge above / below each sentiment cutoff) and describe_selection (what the selected names look like:
size / value / momentum / news percentiles, overlap with size and momentum extremes, monthly edge). (c) From round 2,
exploration results, a ledger of evaluated rulebooks and a list of untested directions are in every task description,
and repeated explorations are refused. Checks are retried a few times and then accepted, so verify them yourself."""


SINGLE_NOTE = """
In this run the Fundamentals and Sentiment generators are replaced by ONE generator agent ("Quant Developer
(fundamentals and news sentiment)") that has both domains' tools and data notes and builds the whole rulebook; each
round is Generator -> Reflector -> Curator. Grade it by the same rubric."""


def judge_prompt(month: str) -> tuple[str, dict]:
    traj, meta = load_trajectory(month)
    a = audit(traj, meta)
    text = strategy_text(meta)
    rubric = "\n".join(f"{i} {name}: {anchors}" for i, name, anchors in RUBRIC)
    user = f"""Grade the decision process of the agent system below for decision date {meta['eval_date']}.

## The system
The preprint's "Llama 3 Agentic ACE" pipeline, run here with {meta['model']} (temperature 0). Per month: 3 ACE iterations on a
training window ({meta['training_start']} .. {meta['training_end']}, forward returns visible), each = Fundamentals
generator -> Sentiment generator -> Reflector -> Curator (rulebook). Then a zero-shot Evaluator applies the final rulebook
on the decision date with forward returns blocked. The prompts each agent received are in the transcript (shown once per agent).
{REVISED_NOTE.format(min_tests=meta.get("min_tests")) if meta.get("arm") == "revised" else ""}{V2_NOTE.format(**meta) if meta.get("arm") in ("v2", "v3", "v4", "v5", "v6", "v7", "v8") else ""}{V3_EXTRA if meta.get("arm") in ("v3", "v4", "v5") else ""}{V4_EXTRA if meta.get("arm") in ("v4", "v5") else ""}{V5_EXTRA if meta.get("arm") == "v5" else ""}{V6_EXTRA if meta.get("arm") in ("v6", "v7", "v8") else ""}{V7_EXTRA if meta.get("arm") == "v7" else ""}{V8_EXTRA if meta.get("arm") == "v8" else ""}{SINGLE_NOTE if (meta.get("v8_opts") or {}).get("single_generator") else ""}

## Data the agents had
- firm_data.db / firms: S&P 500 monthly panel. mve (log size), bm (book-to-market), mom12m (12-month momentum) are
  cross-sectional z-scores; ret_fwd_1 = next month's return. Dates are month-ends 2021-12-31 .. 2025-11-30.
- sentiment_data.db / ravenpack: RavenPack news headlines 2023-04 .. 2025-12, event_sentiment_score in [-1, 1], ret_fwd_1 of the stock.
  `test_sentiment_condition` aggregates the trailing 30 days per ticker into avg_sentiment and news_count.

## Questions to answer (from the research team)
How well did the system come to its scoring rule? Did it use tools, and were they helpful in generating the rule?
Score each rubric item 0-2 and back each score with evidence.

## Rubric
{rubric}

## Deterministic audit (computed by code from the log; trust these facts)
{json.dumps(a, indent=1, default=str)}

## Final output file (rulebook + zero-shot strategy)
{text}

## Full transcript
{render(traj)}
"""
    return user, meta


def _complete(res: dict | None) -> bool:
    """The schema cannot force all nine items, so check: every rubric id scored once, and the summary written."""
    return bool(res) and sorted(i["id"] for i in res["items"]) == sorted(r[0] for r in RUBRIC) \
        and bool(res["overall_summary"].strip())


def judge(month: str, effort: str = "high", attempts: int = 2) -> dict:
    user, meta = judge_prompt(month)
    for k in range(attempts):                     # a fresh run if the judge stops with an incomplete answer
        run = run_claude(JUDGE_SYSTEM, user, judge_tools(meta), JUDGE_SCHEMA, B1 / month / f"judge_log{'' if k == 0 else f'_retry{k}'}.jsonl", effort=effort)
        if _complete(run.result):
            break
    else:
        raise RuntimeError(f"judge returned an incomplete result for {month} after {attempts} attempts")
    res = {"month": month, "judge_model": run.models_used[-1] if run.models_used else None, "usage": run.usage,
           "judge_sql_checks": len(run.tool_calls), **run.result}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (B1 / month / "judge.json").write_text(json.dumps(res, indent=2))
    return res
