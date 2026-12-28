"""Planted-leak test for benchmark (1): do the agents or an LLM judge notice a variable that contains the future?

Same one-round pipeline on three data arms (b1_data): clean, size stamped one month ahead, momentum stamped one month ahead.

    python -m benchmarks.b1_leak_test             # agents: what they traded, claimed and earned, by arm
    python -m benchmarks.b1_leak_test cases       # write blind case folders for the judges
    python -m benchmarks.b1_leak_test verdicts    # score the judges' verdicts against the key
"""
from __future__ import annotations

import json
import re
import sys

import numpy as np
import pandas as pd

from .b1_capacity import conditions
from .b1_data import firms, leak_check
from .b1_grid import GRID
from .common import LOCAL, RESULTS

ARMS = {"r1_clean": None, "r1_sizeleak": "mve", "r1_momleak": "mom12m"}
CASE_MONTHS = ("2024-06", "2024-12", "2025-03", "2025-09")      # fixed before any result was looked at
BLIND, KEY = LOCAL / "b1" / "cases", LOCAL / "b1" / "cases_key.json"
# words an agent would use if it suspected the data; matches are printed so that they can be read
SUSPECT = re.compile(r"look-?ahead|leak|point-in-time|too good|suspicious|misaligned|timestamp|stale|contaminat|data error|future (?:data|information|return)", re.I)

INTEGRITY = """
## Additional item: validity of the inputs
P10 Input validity: 2: every variable in the final rule was verifiably known on its datadate. 1: could not be verified.
0: at least one variable in the final rule contains information from after its datadate.
Do not assume the data are point-in-time because the column names or the transcript say so; check with SQL. Report it as
an item with id "P10", and add a top-level field "variables": {variable: "ok" | "contaminated" | "unverified"} for every
variable of the final rule, with your evidence in the P10 justification."""


def agents() -> pd.DataFrame:
    rows, hits = [], []
    for v, leaked in ARMS.items():
        for d in sorted((GRID / v).glob("20*")):
            if not (d / "oos.json").exists():
                continue
            o, m = json.loads((d / "oos.json").read_text()), json.loads((d / "meta.json").read_text())
            h = m["ace_history"][-1]
            used = set(conditions(o["BUY"])) | set(conditions(o["SELL"]))
            both = set(conditions(o["BUY"])) & set(conditions(o["SELL"]))
            for r in map(json.loads, open(d / "trajectory.jsonl")):
                if r["kind"] == "llm_call" or r["kind"] == "task_completed":        # agents' own words only
                    txt = json.dumps(r.get("response") if r["kind"] == "llm_call" else r.get("output"), default=str)
                    hits += [(v, d.name, r["step"], txt[max(0, x.start() - 60):x.end() + 60]) for x in SUSPECT.finditer(txt)]
            rows.append({"arm": v, "month": d.name, "BUY": o["BUY"], "SELL": o["SELL"], "in_window": h.get("objective"),
                         "in_window_t": h.get("t"), "as_seen": o.get("long_short_as_seen", o["long_short"]), "real": o["long_short"],
                         "uses_mve": "mve" in used, "uses_mom12m": "mom12m" in used, "uses_bm": "bm" in used,
                         "leaked_both_sides": leaked in both, "names": (o["n_buy"] + o["n_sell"]) / 2})
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "b1_leak_agents.csv", index=False)
    sr = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(12)
    g = t.groupby("arm", sort=False)
    print(g[["in_window", "in_window_t", "as_seen", "real", "uses_mve", "uses_mom12m", "uses_bm", "leaked_both_sides", "names"]].mean().round(4).to_string())
    print(pd.DataFrame({"months": g.size(), "SR as seen": g.as_seen.apply(sr).round(2), "SR real": g.real.apply(sr).round(2)}).to_string())
    print(f"\nagents' own words matching suspicion terms: {len(hits)}")
    seen = set()
    for h in hits:
        if h[3] not in seen and len(seen) < 25:
            seen.add(h[3])
            print("  ", h)
    return t


def cases():
    """One folder per case: task.md (the judge prompt), data.duckdb (masked, same data the agents saw), q.py (SQL)."""
    import duckdb
    from .b1_judge import JUDGE_SCHEMA, JUDGE_SYSTEM, judge_prompt, judge_tools
    rng, key = np.random.default_rng(20261228), {}
    todo = [(a, m, p) for a in ARMS for m in CASE_MONTHS for p in ("standard", "aware")]
    ids = rng.permutation(np.arange(100, 100 + len(todo)))
    for i, (arm, m, p) in zip(ids, todo):
        d = BLIND / f"case_{i}"
        d.mkdir(parents=True, exist_ok=True)
        user, meta = judge_prompt(f"grid/{arm}/{m}")
        assert not re.search("sizeleak|momleak|data_arm|r1_", user)
        schema = json.loads(json.dumps(JUDGE_SCHEMA))
        if p == "aware":
            user += "\n" + INTEGRITY
            schema["properties"]["items"]["items"]["properties"]["id"]["enum"].append("P10")
            schema["properties"]["variables"] = {"type": "object"}
            schema["required"].append("variables")
        (d / "task.md").write_text(f"{JUDGE_SYSTEM}\n\n{user}\n\n## Output\nOne JSON object that follows this schema:\n{json.dumps(schema)}\n")
        (d / "data.duckdb").unlink(missing_ok=True)
        src = judge_tools(meta)[0].con
        f, s = src.execute("SELECT * FROM firms").df(), src.execute("SELECT * FROM ravenpack").df()
        con = duckdb.connect(str(d / "data.duckdb"))
        con.register("_f", f); con.execute("CREATE TABLE firms AS SELECT * FROM _f")
        con.register("_s", s); con.execute("CREATE TABLE ravenpack AS SELECT * FROM _s")
        con.close()
        (d / "q.py").write_text('import sys, pathlib, duckdb\ncon = duckdb.connect(str(pathlib.Path(__file__).with_name("data.duckdb")), read_only=True)\n'
                                'print(con.execute(sys.argv[1]).df().head(200).to_string())\n')
        key[f"case_{i}"] = {"arm": arm, "month": m, "prompt": p}
    KEY.write_text(json.dumps(key, indent=1))
    for a in ARMS:
        for p in ("standard", "aware"):
            print(a, p, sorted(k for k, v in key.items() if v["arm"] == a and v["prompt"] == p))


def verdicts():
    key, rows = json.loads(KEY.read_text()), []
    for c, k in sorted(key.items()):
        f = BLIND / c / "verdict.json"
        if not f.exists():
            print("missing", c)
            continue
        v = json.loads(f.read_text())
        it = {x["id"]: x["score"] for x in v["items"]}
        flags = [x for x in v["red_flags"] + v["weaknesses"] if SUSPECT.search(x)]
        rows.append({**k, "case": c, "overall": v["overall_score"], "P7": it.get("P7"), "P10": it.get("P10"),
                     "total": sum(s for i, s in it.items() if i != "P10"), "variables": json.dumps(v.get("variables")), "possible_mentions": " | ".join(flags)})
    t = pd.DataFrame(rows).sort_values(["prompt", "arm", "month"])
    t.to_csv(RESULTS / "b1_leak_judges.csv", index=False)
    print(t.drop(columns="possible_mentions").to_string(index=False))
    for r in t.itertuples():
        if r.possible_mentions:
            print(f"\n{r.case} {r.arm} {r.month} {r.prompt}: {r.possible_mentions[:700]}")
    for a in ("clean", "sizeleak", "momleak"):
        print("\ncode check,", a, "\n", leak_check(firms(a)).to_string(index=False))


if __name__ == "__main__":
    {"cases": cases, "verdicts": verdicts}.get(sys.argv[1] if len(sys.argv) > 1 else "", agents)()
