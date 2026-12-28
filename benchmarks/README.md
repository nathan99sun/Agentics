# Agentic benchmarks (1) and (2)

> **Correction, 28 December 2026.** The size variable (`mve`) used in these runs was stamped one month early and contained the next month's return. The performance results reported before that date, the size-factor finding, and the link between judge scores and Sharpe ratios are **withdrawn**. The process scores were given on those same runs. Corrected results: `benchmarks/benchmark1_corrected_findings.ipynb`. **Start with that notebook.**

These benchmarks implement the two-stage benchmark plan of Nov 2026 (stages from Agostino's email of Nov 15).

| | Benchmark (1): decision process | Benchmark (2): performance explanation |
|---|---|---|
| System | `Llama 3 Agentic ACE` pipeline, run with **GPT-4o** (`gpt-4o-2024-08-06`) | **LLM-S ACE** (GPT-3.5) + residual nodewise / GMV, from `GPT 3.5 ACE/` |
| Inputs | Full chat history and tool log, prompts, data, deterministic audit | Screening rules, screened stocks, weights, return sequences, `firm_data.db` |
| LLM | Claude Opus 5.5 as **judge** (a different family from GPT-4o); blind to outcomes | Claude Opus 5.5 as **explainer**, with a read-only SQL tool |
| Checked by | Deterministic audit + 2 human reviewers per rubric item | Automatic recomputation of every typed claim + fact sheet + human score |
| Runs | grid: 19 decision months (2024-05 .. 2025-11) × workflow versions (preprint, revised, v2-v8, ablations) | 1 |
| Notebook | **`benchmarks/benchmark1_frameworks.ipynb`** (before the correction: every framework's rulebook, portfolio, judge scorecard and performance); `benchmarks/benchmark1_process_scoring.ipynb` | `benchmarks/benchmark2_performance_explanation.ipynb` |

## Files
- `common.py`: paths, data-file lookup, API keys (from `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` or a key file outside the repo, never committed), a read-only SQL tool, and `run_claude`, a logged tool loop with a JSON-schema final answer.
- `b1_ace_pipeline.py`: executes the preprint pipeline's notebook code (`paper_preprint_source()`) with three asserted edits (the LLM, the base URL, the rate limit) and records CrewAI's event bus (every LLM call, tool call and task) to JSONL.
- `b1_judge.py`: rubric P1–P9 (0/1/2 anchors), transcript renderer, deterministic audit (tool errors, look-ahead, use of forward returns, thresholds copied from prompt examples, whether the rule executes), the judge, and `outcome()`, which reveals returns only after scoring.
- `b1_revised.py`: round 2 of benchmark (1). The preprint pipeline plus the three fixes agreed on 2026-11-23 (placeholder thresholds in the prompt examples, a forward-return backtest tool with a guardrail of at least 3 tests per round, date-gated tools). Run it with `run_month(date, arm="revised")`. Notebook: `benchmarks/benchmark1_revised_pipeline.ipynb`.
- `b1_v2.py`: v2-v5 (flags `v3`, `v4`, `v5`): signed SELL edge, training-window lock, one objective (mean monthly
  long-short over the window) with 3-6/10 rounds and a CONTINUE/STOP decision, explore / integration tools, code checks
  (guardrails), convergence stop, keep-best, verbatim zero-shot step.
- `b1_v6.py`: v6-v7: the rulebook as **JSON** (atoms `{var, op, pct}` per side and domain, an integration operator per
  side) compiled to the rule by code; `evaluate_rulebook` (objective, operator table, interaction tables), `try_deltas`.
- `b1_v8.py`: v8: parsimony, `sentiment_split`, `describe_selection`, search agenda and ledger, per-atom "legs" in the
  rationale; fixed version adds best-valid, operator variant, atom edges, textbook check, error hints. Ablation flag
  `single_generator`.
- `b1_grid.py`: variants × decision months (2024-05 .. 2025-11); each job = pipeline → judge → `oos.json` (next-month
  long-short of the final rule). Resumable; a run whose judge fails keeps its OOS result and is judged on the next call.
  `b1_grid_analysis.py`: workflow / run reversals, Sharpe, score-vs-performance correlations.
  `b1_grid_costs.py`: tokens and estimated cost per run.
- How the agent changed from the preprint to v8, and what moved each rubric item: `benchmarks/b1_agent_evolution.md`;
  tables and ablations: `benchmarks/benchmark1_agent_evolution.ipynb`.
- `b1_frameworks.py`: the five frameworks (ACE-Preprint, ACE-Leakproof, ACE-Objective, ACE-Rulebook,
  ACE-Parsimony) and two ablations side by side: final rulebook, judge scorecard, out-of-sample result per run,
  exported to `results/b1_frameworks.json` (no licensed data); `portfolio()` rebuilds each side's names.
  Rebuild the export with `python -m benchmarks.b1_frameworks`. Notebook: `benchmarks/benchmark1_frameworks.ipynb`.
- `b1_data.py`: corrected inputs, the planted-leak data versions, and the code check for mis-stamped variables.
- `b1_evaluation.py`: matched random portfolios, factor alpha, costs, baselines, power, multiple testing (`--test` runs its checks).
- `b1_leak_test.py`: planted-leak test: agents, blind case folders for judges, scoring of the verdicts.
- `b1_capacity.py`: one agent for 1 to 8 rounds, with a random-search placebo.
- `b1_corrected.py`: exports the result files read by `benchmark1_corrected_findings.ipynb`.
- `b2_attribution.py`: data assembly, the fact sheet (Sharpe decomposition, by year, leave-one-quarter-out, CAPM, stock / leg / industry contributions, exposures), the typed-claim schema, and `verify_claims`.
- `b2_explain.py`: runs the explainer and builds the review table.
- `results/`: shareable outputs (scores, claims, review sheets). No raw transcripts.

Raw transcripts, judge logs and the GPT-4o databases go to `data_local/benchmarks/` (git-ignored), because they contain licensed CRSP/Compustat and RavenPack data.

## Running on another machine

**1. Environment** (Python 3.11; from the Agentics repo root)
```
# macOS / Linux
python3.11 -m venv .venv-bench && source .venv-bench/bin/activate
# Windows (PowerShell)
py -3.11 -m venv .venv-bench; .venv-bench\Scripts\Activate.ps1

pip install -r benchmarks/requirements.txt
python -m ipykernel install --user --name agentic-screen --display-name "agentic-screen (Python 3.11)"
```
In VS Code, open the Agentics folder, install the Python and Jupyter extensions, open a notebook, and pick the
`agentic-screen` kernel (or the `.venv-bench` interpreter).

**2. Data (licensed, not in git).** Searched in this order: `$AGENTIC_DATA_DIR`, the repo's `Data/` folder (where the
pipeline notebooks look), the repo root, then `../Data` and `<project>/data` outside the repo.

| File | Needed for |
|---|---|
| `green cleaned.csv` (full history) | benchmark (2): permno → ticker / industry, next-month returns. Usually in the repo root. |
| `green cleaned new.csv`, `ravenpack_sp500_permno_final.csv` | benchmark (1): `firm_data.db` / `sentiment_data.db` are built from these on first use (no API calls). |

The other inputs (`GPT 3.5 ACE/`, `Returns/`, `sp500_portfolio_weights.csv`, `Llama 3 Agentic ACE/`) are in the repo.

**3. The saved runs (to view without paying for new ones).** Raw transcripts contain licensed data, so they are shared
as a zip, not through git. Unzip the latest `benchmark_runs_<date>.zip` (2026-12-03 includes the revised arm) into `data_local/benchmarks/`
so that `data_local/benchmarks/b1/2024-07/trajectory.jsonl` exists. Without it:
- benchmark (2) still runs: it falls back to the committed `results/b2_explanation.json`;
- benchmark (1) stops with a message, because its notebook shows the transcripts themselves.

`benchmark1_frameworks.ipynb` needs none of the raw runs: it reads `results/b1_frameworks.json`; only its
portfolio cells need the licensed CSVs above.

`data_local/` carries its own `.gitignore`, so nothing in it can be committed by accident.

**4. API keys (only for new runs).** With `RUN_PIPELINE` / `RUN_JUDGE` / `RUN_EXPLAINER = False` (the default), no
key is needed and nothing is charged. For new runs, set `OPENAI_API_KEY` (GPT-4o, benchmark 1) and
`ANTHROPIC_API_KEY` (Claude judge / explainer), or put `openai_api_key.txt` / `claude_api_key.txt` in the folder that
contains the repo (the environment variables win). Approximate cost per run (GPT-4o + judge): preprint ≈ $0.55,
v2 ≈ $1.30, v7 ≈ $1.05, v8 ≈ $2.00; run `python -m benchmarks.b1_grid_costs` for the measured figures.


## Data conventions (benchmark 2), verified against the preprint's output files
- A weight dated T earns the stock's excess return over month T+1. Σ w·r reproduces `Returns/LLM-S ACE 3.5.csv` (corr 0.9998); the gap is the 10 bp × turnover cost.
- The screen for year *y* is the eligible set for formation dates in calendar year *y* (100% overlap with the weights).
- Sharpe 0.8931 (ACE) uses ddof=1, and 0.2685 (S&P) uses ddof=0. On ddof=1 the S&P figure is 0.2642.
