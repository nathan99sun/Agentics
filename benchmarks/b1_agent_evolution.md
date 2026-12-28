# Benchmark (1): how the agent changed from the preprint pipeline to v8

> **Correction, 28 December 2026.** The size variable (`mve`) used in these runs was stamped one month early and contained the next month's return. The performance results in this file, the size-factor finding, and the link between judge scores and Sharpe ratios are **withdrawn**. The process scores were given on those same runs. Corrected results: `benchmarks/benchmark1_corrected_findings.ipynb`.

*Updated 2026-12-21. Code: `benchmarks/` (`b1_ace_pipeline.py`, `b1_revised.py`, `b1_v2.py`, `b1_v6.py`, `b1_v8.py`).
Runs: `data_local/benchmarks/b1/grid/<variant>/<YYYY-MM>/` (git-ignored). Model: GPT-4o (`gpt-4o-2024-08-06`, temperature 0).
Judge: Claude Opus 5.5, rubric P1-P9 (0/1/2 each, total 0-18) plus an overall 0/1/2, blind to outcomes.*

## 0. Version names and findings (short version; the shared doc carries the same)

| Name | Code id | What it adds (cumulative) |
|---|---|---|
| ACE-Preprint | preprint | The published four-agent ACE pipeline |
| ACE-Leakproof | revised | Placeholder thresholds in prompts, date-gated tools, a backtest tool |
| ACE-Objective | v2 | One objective (mean monthly long-short), window lock, CONTINUE/STOP rounds |
| ACE-Rulebook | v7 | JSON rulebook compiled by code; exploration, operator and delta-test tools; code checks; must use the best integration operator |
| ACE-Parsimony | v8 | Sentiment must add 0.002/month to stay, disjoint sides, cited per-condition rationale, search agenda |
| ACE-Parsimony, 1 round | v8_1round | Ablation: one round |
| ACE-Parsimony, 1 generator | v8_single | Ablation: one generator agent instead of the fundamentals + sentiment pair |

ACE-Rulebook was built in four steps (v3-v6, section 2) that only ran the Jul/Aug 2024 pilot. Over 19 months
ACE-Parsimony scores the same as ACE-Rulebook (14.79 of 18).

- Structure, not more agents, raised the judge's rubric from 7.9 to 14.8 of 18 (ACE-Preprint to ACE-Parsimony), and
  to 15.1 in the ablations. P4, P5, P9 still ~1.
- ACE-Parsimony with one round, or with one generator, scores as well on the judge (15.1 vs 14.8) and no worse out of
  sample; one round costs a third as much.
- Out-of-sample returns are mostly the size factor: long largest 10% / short smallest 10% earned Sharpe 3.15 over the
  same 19 months; ACE-Parsimony and its ablations 1.5-3.5, correlated 0.75-0.87 with it.
- Rubric vs Sharpe across 10 workflows: Spearman +0.86, but the top four share one size bet.

The sections below use the code ids (preprint, revised, v2 ... v8).

## 1. Summary

The preprint pipeline and the current version (v8) have the same skeleton. Each month runs an ACE loop on a 12-month
training window, Fundamentals generator → Sentiment generator → Reflector → Curator, then a zero-shot Evaluator applies
the final rulebook on the decision date with forward returns blocked. Almost everything around that skeleton has changed:

| | Preprint | v8 (current) |
|---|---|---|
| What the agents edit | A free-text strategy document with example thresholds in the prompt | A **JSON rulebook**: atoms `{var, op, pct}` per side and domain, one integration operator per side, rationale, provenance, legs; **code** compiles it to the boolean rule |
| What "good" means | Nothing explicit ("test hypotheses against ret_fwd_1") | One **objective**: mean monthly long-short return of the compiled rule over the training window; shown after every round |
| How long it runs | Exactly 3 iterations | 3 to 10 rounds; the Curator writes `DECISION: CONTINUE/STOP`; the code stops after 2 rounds without gain and keeps the best round |
| Tools | Raw SQL and condition testers that **count firms** (no returns) | `explore_variable`, `evaluate_rulebook` (objective + operator table + interaction table + atom table), `try_deltas`, `sentiment_split`, `describe_selection`, `count_unified_rule` |
| Data discipline | Tools default to the decision date; the whole history is queryable | Every tool is locked to the training window; the evaluation step sees no returns |
| Checks by code | None | Guardrails reject outputs that skip testing, are not evaluated, select fewer than 5 names a month, have overlapping BUY/SELL, choose a worse integration operator, misquote numbers, ... |

Judge scores, Jul and Aug 2024 (the two pilot months every version was run on), mean of the two:

| Version | P1 explore | P2 test | P3 trace | P4 tools | P5 integr. | P6 well-formed | P7 no look-ahead | P8 fidelity | P9 rationale | Total /18 | Overall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| preprint | 1.0 | 0.5 | 0.0 | 1.0 | 1.0 | 1.5 | 1.0 | 2.0 | 0.5 | 8.5 | 0 |
| revised | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.5 | 1.0 | 2.0 | 0.0 | 9.0 | 1 |
| v2 | 1.0 | 1.5 | 1.0 | 1.0 | 1.0 | 2.0 | **2.0** | 2.0 | 1.0 | 12.5 | 1 |
| v3 | **2.0** | **2.0** | 1.5 | 1.0 | 1.0 | 1.0 | 2.0 | 1.0 | 1.0 | 12.5 | 1 |
| v4 | 2.0 | 2.0 | **2.0** | 1.0 | 1.0 | 1.0 | 2.0 | 1.5 | 1.0 | 13.5 | 1 |
| v5 | 2.0 | 2.0 | 2.0 | 1.0 | 1.5 | **2.0** | 2.0 | **2.0** | 1.0 | 15.5 | 1 |
| v6 | 2.0 | 1.5 | 1.5 | 1.5 | 1.0 | 1.5 | 2.0 | 2.0 | 1.0 | 14.0 | 1 |
| v7 | 2.0 | 2.0 | 2.0 | 1.0 | 1.0 | 2.0 | 2.0 | 2.0 | 1.0 | 15.0 | 1 |
| v8 | 2.0 | 2.0 | 2.0 | 1.0 | 1.5 | 2.0 | 2.0 | 2.0 | 1.0 | 15.5 | 1 |

On the full 19-month grid (May 2024 to Nov 2025): preprint 7.9/18 (overall 0.00), revised 9.2 (0.95), v2 12.0 (1.00),
v7 14.8 (1.05; one month, May 2024, scored overall 2). Items now at 2 in almost every run: P1, P2, P3, P6, P7, P8.
Items stuck at 1: **P4** (redundant calls), **P5** (integration argued from evidence), **P9** (rationale accuracy).

Key findings for the update (details in sections 4-6):
- The process score rose from 7.9 to about 15 of 18, through the objective, percentile thresholds, window lock,
  exploration tools, code checks and the code-compiled JSON rulebook (section 4). P4, P5 and P9 are still ~1.
- Ablations (19 months each): **one ACE round** and **one generator agent** score the same as v8 (15.1 vs 14.8) and are
  not worse out of sample (Sharpe 3.0 and 3.5 vs 1.5; differences not significant). The one-round version costs a
  third as much. The multi-round loop and the two-generator split add cost without measurable benefit (section 6).
- Out of sample, the agents' return is mostly the **size factor**: a plain "long largest 10%, short smallest 10% by
  mve" rule earned a Sharpe of 3.15 over the same months, and the v8 variants' returns correlate 0.75-0.87 with it
  (section 5).
- Higher judge scores go with better OOS performance across workflows (Spearman +0.86 with Sharpe over 10
  workflows), but the top four are one correlated family making the same size bet (section 5).

## 2. The pipeline, before and after

```
PREPRINT                                              v8
--------                                              --
for i in 1..3:                                        for round in 1..10:
  Fundamentals gen  (SQL, count tester)                 Fundamentals gen  (explore_variable, evaluate_rulebook)   >= 2 evaluations
  Sentiment gen     (SQL, count tester)                 Sentiment gen     (+ sentiment_split)                    >= 2 evaluations
  Reflector         (no tools) -> "delta updates"       Reflector         (try_deltas, evaluate_rulebook)        >= 1 try_deltas
  Curator           (no tools) -> new rulebook text     Curator           (evaluate_rulebook, describe_selection) -> rulebook JSON
                                                          + code checks (guardrail, up to 4 retries)
                                                        code: compile JSON -> rule, score objective, append history
                                                        stop if round >= 3 and (Curator says STOP or 2 rounds without gain)
                                                      code: keep the best valid round
Evaluator (SQL, testers): "explore extremes,          Evaluator: copy the compiled rule verbatim, call count_unified_rule once
  verify, output strategy" -> may rewrite the rule      (no returns); a guardrail checks the rule is reproduced exactly
```

## 3. Component by component: previous vs current

### 3.1 Agents and roles
- **Unchanged since the preprint:** the five agents, their roles, goals and backstories (data notes on mve, bm,
  mom12m and on 30-day RavenPack aggregation), `temperature=0`.
- **Added to every backstory (v2):** a sign convention. BUY edge = BUY − universe, SELL (short) edge = universe − SELL,
  so "+0.09 means shorting earned 9 points". In the preprint the agents read "SELL return − universe > 0" as support
  for a SELL rule.
- **Tools moved to the Reflector and Curator (v2 onward).** In the preprint they have no tools; they rewrite text.

### 3.2 Task prompts
Preprint, the entire task descriptions (round-independent except for the rulebook text):
- Generators: *"Generate fundamental [sentiment] rules for {start} to {end}. Test hypotheses against 'ret_fwd_1'. CURRENT RULEBOOK: ..."*
- Reflector: *"Analyze BOTH the fundamental and sentiment execution logs. Output targeted 'delta' updates."*
- Curator: *"Integrate the Reflector's delta updates into the master rulebook."*
- Expected outputs: free-text templates with **numeric example rules** (`bm > 1.15 AND mom12m > 0.73 ...`,
  `avg_sentiment > 0.85 AND news_count >= 5`), which the agents copied (P3 = 0).

v8, each task description is built by code every round and contains:
1. the role's job this round (e.g. Fundamentals: "improve fundamental.buy / fundamental.sell atoms; evaluate at least
   2 complete candidate rulebooks; in round 1 use F_ONLY on both sides");
2. `OBJECTIVE_NOTE`: what to maximize; the window; the JSON schema (`SCHEMA_NOTE`);
3. the **score history** (objective, t, names per side, operators, decision of every earlier round; the best so far);
4. the **current master rulebook JSON**;
5. from round 2: the **exploration results** (so variables are not re-explored), a **search agenda** (unexplored
   variables, untested neighbouring cutoffs, extra atoms, operators and min_news values not tried yet) and a **ledger**
   of the rulebooks already evaluated with whether each is acceptable as final;
6. for the Curator: the rules the code will check (parsimony, disjointness, best acceptable rulebook, quote the
   fundamentals-only objective) and the format of the rationale (`LEGS_NOTE`: one entry per atom with mechanism,
   evidence, textbook sign, risk, plus the textbook signs of size, value, momentum and news sentiment).

The example thresholds were replaced by placeholders X1, X2, ... in the revised arm and disappeared entirely with the
JSON schema in v6.

### 3.3 Rule representation (the change that made integration criticisable)
- **Preprint to v5: free text.** Each generator writes a BUY/SELL rule as text; the Curator writes a "unified boolean
  rule". "Integration" in practice meant appending a sentiment clause to a fundamental rule; the judge saw the
  structure asserted, not argued (P5 = 1). Thresholds were arbitrary numbers (P3), and rules could be unexecutable or
  depend on how firms without news (NULL sentiment) were treated (P6).
- **v6 onward: a JSON rulebook**
  ```json
  {"fundamental": {"buy": [{"var": "mve", "op": ">", "pct": 80}], "sell": [{"var": "mve", "op": "<", "pct": 20}]},
   "sentiment":   {"buy": [{"var": "avg_sentiment", "op": ">", "pct": 70}], "sell": [], "min_news": 3},
   "integration": {"buy": "AND", "sell": "F_ONLY"},
   "rationale": "...", "provenance": {...}, "legs": [{"leg": "BUY mve > p80", "mechanism": "...", "evidence": "...",
   "textbook_sign": "...", "risk": "..."}]}
  ```
  - An atom's threshold is a **training-window percentile**; code converts it to a value, so every threshold is traceable (P3).
  - **Integration is an explicit operator per side:** AND, OR, F_VETO (fundamentals select; names whose sentiment
    points the other way are removed), S_VETO, F_ONLY, S_ONLY. The Reflector can propose and test it like any other
    field, as a delta `{"path": "integration.buy", "value": "F_VETO"}`, and the Curator must defend it with numbers.
  - **Code compiles the JSON** into a NULL-safe SQL rule (sentiment conditions become `(news_count >= m AND ...)`),
    so the training evaluation, the zero-shot step, the judge and the out-of-sample return all use the same rule.

### 3.4 Objective and feedback
- **Preprint:** no objective. The count tester reports how many firms pass a condition, not how they performed;
  returns are only reachable through hand-written SQL.
- **revised:** a backtest tool per generator (monthly averages, spread, t, hit rate); at least 3 tests per round.
- **v2:** **one objective**: the mean monthly long-short return of the unified rule over the training window (an empty
  side counts as 0 that month). A combined-rule backtest tool is given to the generators, the Reflector (≥ 2 calls per
  round) and the Curator. After each round the code scores the curated rule and shows the history to the next round.
- **v6:** `evaluate_rulebook` returns the objective plus the **operator table** (edge of every integration operator on
  each side for the same atoms) and **interaction tables** (how the fundamental names do when sentiment agrees /
  disagrees / is neutral / is missing).
- **v8:** also `sentiment_split` (where sentiment separates winners from losers among the fundamental names),
  `describe_selection` (what the selected names look like: size / value / momentum / news percentiles, overlap with
  extremes, month-by-month edge), an **atom table** (each atom's own edge), and an evaluated **best-operator variant**.

### 3.5 Loop control and early stopping
| | Rounds | Stop | Final rulebook |
|---|---|---|---|
| Preprint | exactly 3 | none | output of round 3, whatever it is |
| v2 | 3 to 6 | Curator's `DECISION: STOP` honoured from round 3 | last round |
| v3 | 3 to 6 | same | **keep_best**: best-scoring round |
| v4 onward | 3 to **10** | STOP from round 3, or **convergence**: 2 rounds without a gain > 1bp | best round **without problems** |

In practice the Curator stops early: v7 stopped at round 3 in all 19 months and the code kept round 1 or 2 in 17 of 19.
v8 ran 3 rounds in July and 5 in August 2024, improving twice in August (0.0367 → 0.0443 → 0.0481).

### 3.6 Checks by code (guardrails)
Each check rejects the agent's output with a specific message and lets it retry (3-4 times); after that the output
is accepted and the shortfall logged, so the judge verifies them independently.

| Version | Check | Aimed at |
|---|---|---|
| revised | generators must call their backtest ≥ 3 times per round | P2 |
| v2 | Reflector must backtest the current and a candidate rule | P2, P4 |
| v3 | the Curator's rule must have been backtested exactly as written; repeated backtests do not count | P3, P4 |
| v4 | zero-shot step reproduces the rule verbatim; each side uses both domains; ≥ 5 names/month and ≥ 1 every month; every threshold is a printed percentile; the rationale quotes the objective | P8, P5, P6, P3, P9 |
| v5 | selection must not change when NULL sentiment is filled in; rationale states the fundamentals-only objective | P6, P9 |
| v6 | rulebook parses against the schema; it was evaluated; ≥ 5 names | P6 |
| v7 | each side's operator is the best valid row of the operator table; quote the fundamentals-only objective | P5, P9 |
| v8 | parsimony (sentiment enters a side only if it beats F_ONLY/S_ONLY by ≥ 0.002/month); BUY and SELL disjoint; every atom's variable explored; one legs entry per atom, numbers copied from tool output, "significant" only with abs(t) ≥ 2 | P5, P6, P9 |
| v8 (fixed) | finish no more than 0.003 below the best acceptable rulebook already evaluated; each leg quotes its own atom's edge; textbook sign checked by code; legs only for atoms the rule uses; schema errors say how to fix them | P2, P5, P9, P4 |

### 3.7 Data discipline
- **Preprint:** tools default to the decision date and query the whole history, so look-ahead is possible.
- **revised (date_gate):** every tool needs an explicit date; dates after the phase cutoff are refused; headlines are
  removed from the views (RavenPack licence).
- **v2 (window_lock):** nothing before the training window either; backtests take no dates. P7 has been 2 since.

### 3.8 The zero-shot step
- **Preprint:** *"explore extreme values ..., verify your rule combinations ..., output the final strategy"*; the
  Evaluator could and did rewrite the rule.
- **v4/v5 onward:** *"apply this optimized rulebook WITHOUT CHANGING IT"*; one call to `count_unified_rule` (BUY/SELL
  counts on the decision date, no returns); a guardrail checks the rule is reproduced verbatim. P8 = 2 since v5.

## 4. What caused the improvements

The attribution below compares consecutive versions on the same two months, with the judge's justifications as
evidence. It is observational (2 months per version; v2 and v7 also on 19 months), so read it as "the mechanism the
judge credited", not as a controlled effect size.

| Item | Moved | Mechanism the judge credited |
|---|---|---|
| P2 test vs outcomes | 0.3 → 1.8-2.0 | backtest tools (revised) and, above all, **one objective + score history** (v2): candidates are compared on realized in-window returns |
| P3 traceable | 0.0 → 1.0 → 2.0 | **placeholders** removed copied thresholds (revised); **percentile thresholds** (v3-v4 grid, v6 atoms) made every number a tool output |
| P7 no look-ahead | 1.0 → 2.0 | **window_lock** (v2) |
| P1 exploration | 1.0 → 2.0 | **explore tools** (v3 `describe_variables` / `threshold_grid`, v6 `explore_variable`) |
| P6 well-formed | 1.1 → 2.0 | **coverage ≥ 5 names**, **NULL-safe** sentiment (v4-v5), **code-compiled JSON** (v6+), disjointness (v8) |
| P8 fidelity | 1.9 → 2.0 (dipped in v3-v4) | **verbatim guardrail + count tool** (v4-v5) |
| P5 integration | ~1 → 1-2 | the **operator table** and **interaction table** (v6), argmax / parsimony checks (v7-v8), the **evaluated best-operator variant** (v8 fixed). Scores 2 when the rationale cites the operator rows; 1 when it argues only from the overall objective |
| P4 tool use | ~1 (1.5 in v6) | **not solved**: the judge penalises repeated or refused calls and errors not diagnosed. v6's lean toolset helped once; v8 fixed removed repeated schema errors but the Curator still re-calls `describe_selection` each round |
| P9 rationale | 0.4 → ~1 | quoting checks (v4-v8) fixed misquoted numbers; still 1 because of **wrong economic claims** (size-premium sign, misreading "avg_sentiment < p90" as negative sentiment, summary contradicting the legs) |
| Overall | 0 → 1 | the preprint failed on P3/P7 (copied thresholds, look-ahead); every later version is a credible process but not "exemplary" |

## 5. Out-of-sample performance (19 months, same weighting for every workflow)
Equal-weighted long-short = (BUY − universe) + (universe − SELL); an empty or unparseable side earns 0.

| Workflow | Rubric /18 | Mean monthly L/S | Sharpe (ann.) | Hit rate | Median names (total) | Runs with an empty side |
|---|---|---|---|---|---|---|
| preprint_4o | 7.9 | −0.92% | −0.70 | 21% | 11 | 10/19 |
| preprint_mini | 6.9 | +0.00% | 0.00 | 32% | 22 | 12/19 |
| revised_4o | 9.2 | +0.18% | 0.26 | 37% | 26 | 7/19 |
| revised_mini | 10.1 | −0.61% | −0.69 | 37% | 59 | 7/19 |
| v2_4o | 12.0 | +0.30% | 0.20 | 53% | 9 | 8/19 |
| v2_mini | 12.3 | +0.20% | 0.12 | 42% | 9 | 8/19 |
| v7_4o | 14.8 | +2.93% | 1.68 | 74% | 47 | 0/19 |
| v8_4o | 14.8 | +2.86% | 1.50 | 68% | 44 | 0/19 |
| v8_1round_4o (ablation) | 15.1 | +3.77% | 3.04 | 84% | 49 | 0/19 |
| v8_single_4o (ablation) | 15.1 | +4.44% | 3.54 | 79% | 37 | 0/19 |
| *No agent: long top 10% mve, short bottom 10%* | – | +3.18% | 3.15 | 79% | ~100 | – |
| *No agent: same with top / bottom 5%* | – | +4.09% | 3.34 | 84% | ~50 | – |

**The size factor explains most of the agents' out-of-sample return.** Every v8 rule uses mve (13 of 19 one-round
rules use only mve), and the monthly returns of v8 and its ablations correlate 0.75-0.87 with a plain "long the
largest 10%, short the smallest 10%" rule. That rule alone earned a Sharpe of 3.15 over these 19 months, in which
large caps beat small caps almost every month. The agents with a good process find this in-window pattern (buy large,
short small, against the textbook size premium) and carry it forward; the best variants roughly match the mechanical
rule, and v7/v8 trail it. So the OOS numbers measure whether the agent identified the regime, not skill beyond it.

Does a higher judge score go with better performance? With all 10 workflows: Spearman of the mean rubric with Sharpe
+0.86 (p 0.001), with mean return +0.92, with hit rate +0.96; run by run +0.36 (+0.40 within month); 44 workflow
pairs, 14% reversals. Two caveats make this weaker than it looks. (1) The four best workflows are one family (v7, v8
and its two ablations), with correlated returns (0.67-0.84) and the same size bet, so they are not independent
evidence. On the 7 workflows before v8 the figures were +0.61 for Sharpe (p 0.15), +0.17 run by run. (2) Part of the
link is by construction: the higher-scoring versions also force sensible portfolios (both sides non-empty, ≥ 5
names). Fair reading: a higher process score goes with avoiding broken rules and with finding the in-window factor
that persisted; it does not yet show skill beyond that factor.

## 6. Ablations of v8 (2026-12-21, all 19 months)
- `v8_1round_4o`: one ACE round (min = max = 1): no iteration, no score history, no ledger or search agenda.
- `v8_single_4o`: one generator agent with both domains' tools and data notes instead of the Fundamentals + Sentiment
  pair (it must evaluate 4 candidates per round, as the two did together). Reflector and Curator unchanged.

| | v8 | 1 round | single generator |
|---|---|---|---|
| Rubric /18 (overall) | 14.79 (1.00) | 15.05 (1.05; one overall 2, Aug 2025) | 15.11 (1.00) |
| P4 / P5 / P9 | 1.00 / 1.11 / 0.79 | 1.16 / 1.05 / 0.84 | 1.05 / 1.21 / 0.84 |
| Mean monthly L/S, Sharpe, hit rate | +2.86%, 1.50, 68% | +3.77%, 3.04, 84% | +4.44%, 3.54, 79% |
| Rounds, GPT tokens per run | 3.1, 275k | 1.0, 62k | 3.0, 271k |
| Cost per run (GPT + judge) | $1.83 | $0.62 | $1.74 |
| Rules using sentiment | 10/19 | 3/19 | 11/19 |

Paired by month against v8: neither ablation is worse. Rubric difference −0.26 (1 round; v8 higher in 4/19 months,
p 0.24) and −0.32 (single; 3/19, p 0.19); next-month L/S difference −0.9 points (1 round; v8 better in 8/19, p 0.31)
and −1.6 points (single; 7/19, p 0.15). None is significant over 19 months.

Reading: **the extra ACE rounds and the separate generator pair add cost but no measurable quality**, by the judge or
out of sample. Several rounds mostly re-confirm round 1 (v7 kept round 1 or 2 in 17/19 months); when the loop does
move, it tends to add conditions (sentiment, momentum) fitted to 13 training months, and the one-round rules, which
are mostly plain size rules, did at least as well. The items still at 1 (P4, P5, P9) are about tool hygiene and the
quality of the written argument, which neither the number of rounds nor the agent split addresses.

## 7. Where things are in the code
| File | Contents |
|---|---|
| `b1_ace_pipeline.py` | runs the preprint notebook's code unchanged (`paper_preprint_source`); `run_month(eval_date, arm=...)` dispatches to every version; records the transcript |
| `b1_revised.py` | revised arm: anonymize, forward_tests, date_gate |
| `b1_v2.py` | v2-v5 (flags `v3`, `v4`, `v5`): signed edges, window lock, objective loop, explore / integrate tools, guardrails, convergence, keep-best, zero-shot fidelity |
| `b1_v6.py` | v6-v7: JSON rulebook (`normalize`, `compile_rule`, `evaluate`), integration operators, interaction tables, `try_deltas`, operator argmax |
| `b1_v8.py` | v8: parsimony, sentiment_split, describe_selection, search agenda, ledger, legs; fixed version: best_valid, operator variant, atom edges, textbook check, error hints; ablation flag `single_generator` |
| `b1_judge.py` | rubric, audit, judge prompt (with a note per version) |
| `b1_grid.py` | variants × months, each run → judge → `oos.json`; `b1_grid_analysis.py` reversals and Sharpe; `b1_grid_costs.py` tokens and cost |
