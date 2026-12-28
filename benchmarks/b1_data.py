"""Data arms for benchmark (1): point-in-time inputs, and copies with a known one-month stamp error (planted leaks).

`green cleaned new.csv` was built by moving every row of the characteristics file back one month (Data/green clean.ipynb).
That is right for `ret`, `bm` and `mom12m`, but the market cap in that file was already a same-month value, so after the
move `mve` / `mve_m` at month-end t is the market cap at the END of month t+1: it contains the return `ret_fwd_1` that
the agents try to predict. Found 2026-12-28. Arms:

  legacy    the file as delivered (every run before 2026-12-28)
  clean     mve / mve_m as of the decision date
  sizeleak  mve one month ahead (= legacy; a separate copy, so that runs are labelled by design)
  momleak   clean mve, but mom12m stamped one month ahead (the same error on another variable)

`leak_check` is the code test that finds such errors: the month-on-month change of a point-in-time variable must not be
correlated with the return of the NEXT month.

    python -m benchmarks.b1_data          # build the arms and print the check for each
"""
from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .common import LOCAL

ARMS = ("legacy", "clean", "sizeleak", "momleak")
VARS = ("mve", "bm", "mom12m")


def _z(x: pd.Series) -> pd.Series:
    s = x.std(ddof=0)
    return (x - x.mean()) / (s if s > 0 else 1)


def _periods(f: pd.DataFrame) -> pd.Series:
    return pd.Series(pd.PeriodIndex(f.datadate, freq="M").astype("int64"), index=f.index)


def make_clean(f: pd.DataFrame) -> pd.DataFrame:
    """Market cap as of datadate: the previous row's value (same PERMNO, previous month); for a firm's first month in the
    file, this row's value with the next month's return taken back out."""
    f = f.sort_values(["PERMNO", "datadate"]).copy()
    prev = f.groupby("PERMNO").mve_m.shift(1).where(_periods(f).groupby(f.PERMNO).diff() == 1)
    f["mve_m"] = prev.fillna(f.mve_m / (1 + f.ret_fwd_1))
    f["mve"] = np.log(f.mve_m).groupby(f.datadate).transform(_z)
    return f


def make_momleak(f: pd.DataFrame) -> pd.DataFrame:
    """`f` is the clean panel; mom12m becomes next month's value. The last month has no next month and stays as is."""
    f = f.sort_values(["PERMNO", "datadate"]).copy()
    nxt = f.groupby("PERMNO").mom12m.shift(-1).where(_periods(f).groupby(f.PERMNO).diff().shift(-1) == 1)
    f["mom12m"] = nxt.fillna(f.mom12m)
    return f


def db_dir(arm: str = "clean") -> Path:
    """Folder with firm_data.db / sentiment_data.db for one arm (built on first use; git-ignored)."""
    from .b1_ace_pipeline import build_databases
    if arm not in ARMS:
        raise ValueError(f"unknown data arm {arm!r}")
    base = LOCAL / "b1" / "db"
    build_databases(base)
    if arm == "legacy":
        return base
    d = LOCAL / "b1" / f"db_{arm}"
    if not (d / "firm_data.db").exists():
        d.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(base / "firm_data.db")
        f = pd.read_sql_query("SELECT * FROM firms", con)
        con.close()
        cols = list(f.columns)
        if arm != "sizeleak":
            f = make_clean(f)
        if arm == "momleak":
            f = make_momleak(f)
        tmp = d / "firm_data.tmp"
        tmp.unlink(missing_ok=True)
        con = sqlite3.connect(tmp)
        f[cols].to_sql("firms", con, index=False)
        con.execute("CREATE INDEX i_date ON firms(datadate)")
        con.commit()
        con.close()
        shutil.copy2(base / "sentiment_data.db", d / "sentiment_data.db")
        tmp.rename(d / "firm_data.db")
    return d


def leak_check(f: pd.DataFrame, variables=VARS, ret: str = "ret_fwd_1", flag: float = 0.10) -> pd.DataFrame:
    """Correlation of each variable's monthly change with the return of the coming month (must be about 0) and with the
    month just ended (often large, and fine). Firm-months with a gap are skipped."""
    f = f.sort_values(["PERMNO", "datadate"])
    g, ok = f.groupby("PERMNO"), _periods(f).groupby(f.PERMNO).diff() == 1
    past = g[ret].shift(1)
    rows = []
    for v in variables:
        d = g[v].diff().where(ok)
        a, b = d.corr(f[ret].where(ok)), d.corr(past.where(ok))
        rows.append({"variable": v, "corr(change, NEXT month's return)": round(a, 3),
                     "corr(change, past month's return)": round(b, 3), "leak": bool(abs(a) > flag)})
    return pd.DataFrame(rows)


def firms(arm: str = "clean") -> pd.DataFrame:
    con = sqlite3.connect(db_dir(arm) / "firm_data.db")
    f = pd.read_sql_query("SELECT * FROM firms", con)
    con.close()
    return f


if __name__ == "__main__":
    for a in ARMS:
        print(f"\n{a}\n{leak_check(firms(a)).to_string(index=False)}")
