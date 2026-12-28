"""Benchmark (1): statistical evaluation of the agents' BUY/SELL rules, all scored on the point-in-time ("clean") data.

For every grid variant with at least MIN_MONTHS finished months, and for no-agent baselines scored identically:
  performance    mean monthly long-short, Sharpe with a stationary-bootstrap 95% interval and the analytic (Lo 2002, iid
                 with Mertens' skew/kurtosis terms) SE, t-stat, hit rate, turnover and mean net of 10 bp per trade side
  alpha          vs market (equal-weighted universe) + size / value / momentum decile spreads of the same panel, Newey-West
  skill_char     characteristic-matched selection (Daniel et al. 1997): each name minus the OTHER names of its size x bm x
                 momentum cell (sequential terciles); the universe scores exactly 0. "style" = the rest of the return.
  null_pct       percentile of the realised mean among N_NULL random portfolios with the same number of names per side,
                 drawn from the same size deciles in the same months
  power          smallest true mean detectable (80% power, 5% two-sided), months needed for 0.5% and 1% per month
  ex_entrants    the same mean without names that enter the panel that month: the panel's index membership is stamped one
                 month ahead (a firm that joins in month t+1 is already listed at t), so entrants are look-ahead
Holm adjustment is across the agent variants (baselines are not part of the family).

Conventions: long-short = mean(BUY) - mean(SELL), equal weights, an empty side holds the universe, a rule that errors
holds nothing and earns 0 (as in b1_grid.oos). Cost = 10 bp x traded notional (sum of |weight change|, both legs, against
drifted weights, first purchase included, final liquidation not included).

    python -m benchmarks.b1_evaluation            # writes results/b1_evaluation.csv (tidy: strategy, metric, value)
    python -m benchmarks.b1_evaluation --test     # unit tests

Only portfolio-level aggregates are written.
"""
from __future__ import annotations

import argparse
import itertools
import json
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from .b1_data import firms
from .b1_grid import GRID, MONTHS, NAMES
from .b1_judge import cross_section
from .b1_v2 import apply_rule, long_short
from .common import RESULTS

MIN_MONTHS, N_NULL, N_BOOT, BLOCK, COST, TRAIN, MIN_NAMES = 15, 2000, 10000, 3, 0.0010, 12, 5
OUT = RESULTS / "b1_evaluation.csv"
CHARS = ["mve", "bm", "mom12m"]
_X: dict = {}


# ------------------------------------------------------------------------------------------------- data
def month_ends(start: str, end: str) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(start, end, freq="ME")]


def decile(x: pd.Series, q: int = 10) -> np.ndarray:
    """0..q-1 by rank (ties broken by order), equal-sized groups."""
    return np.floor((x.rank(method="first").values - 1) * q / len(x)).astype(int)


def cells(x: pd.DataFrame, grid=(3, 3, 3)) -> np.ndarray:
    """DGTW sequential sort: size, then bm within size, then momentum within both."""
    c = decile(x.mve, grid[0])
    for v, q in zip(("bm", "mom12m"), grid[1:]):
        sub = np.empty(len(x), int)
        for k in np.unique(c):
            i = np.flatnonzero(c == k)
            sub[i] = decile(x[v].iloc[i], q)
        c = c * q + sub
    return c


def matched(r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Return minus the mean of the other names in the cell (leave-one-out, so own-name dilution is removed)."""
    n = np.bincount(c)[c]
    m = (np.bincount(c, r) / np.maximum(np.bincount(c), 1))[c]
    return np.where(n > 1, (r - m) * n / np.maximum(n - 1, 1), 0.0)


def entrants() -> set:
    """(datadate, ticker) of firm-months whose PERMNO was not in the panel the month before."""
    f = firms("clean").sort_values(["PERMNO", "datadate"])
    p = pd.Series(pd.PeriodIndex(f.datadate, freq="M").astype("int64"), index=f.index)
    new = (p.groupby(f.PERMNO).diff() != 1) & (f.datadate > f.datadate.min())
    return set(zip(f.datadate[new], f.ticker[new]))


def X(ev: str) -> pd.DataFrame:
    """Clean cross-section of one month with size decile, matched-return columns and an entrant flag (cached)."""
    if ev not in _X:
        global _ENT
        if "_ENT" not in globals():
            _ENT = entrants()
        x = cross_section(ev, "clean").assign(datadate=ev).reset_index(drop=True)
        x["sd"] = decile(x.mve)
        r = x.ret_fwd_1.values
        x["adj"], x["adj5"] = matched(r, cells(x)), matched(r, cells(x, (5, 3, 3)))
        x["entrant"] = [(ev, t) in _ENT for t in x.ticker]
        _X[ev] = x
    return _X[ev]


# ------------------------------------------------------------------------------------------------- positions
def sides(ev: str, buy: str | None, sell: str | None) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Boolean BUY / SELL vectors on X(ev); a rule that cannot be evaluated holds nothing."""
    x = X(ev)
    z = np.zeros(len(x), bool)
    if not buy or not sell:
        return z, z, "no BUY/SELL line"
    try:
        a = apply_rule(x[["datadate", "ticker", *CHARS, "ret_fwd_1", "avg_sentiment", "news_count"]], buy, sell)
        return a.buy.values == 1, a.sell.values == 1, None
    except Exception as e:
        return z, z, type(e).__name__


def weights(b: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Signed weights whose product with returns is b1_v2.long_short (an empty side holds the universe)."""
    n = len(b)
    if not b.any() and not s.any():
        return np.zeros(n)
    return (b / b.sum() if b.any() else np.full(n, 1 / n)) - (s / s.sum() if s.any() else np.full(n, 1 / n))


def load_variants() -> dict[str, dict[str, tuple]]:
    out = {}
    for d in sorted(GRID.iterdir()):
        if d.name.startswith("_") or not d.is_dir():
            continue
        P = {}
        for ev in MONTHS:
            f = d / ev[:7] / "oos.json"
            if f.exists():
                o = json.loads(f.read_text())
                b, s, err = sides(ev, o["BUY"], o["SELL"])
                P[ev] = (b, s, err, o)
        if len(P) >= MIN_MONTHS:
            out[d.name] = P
    return out


# ------------------------------------------------------------------------------------------------- baselines
def extremes(x: np.ndarray, frac: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    """Top and bottom decile (NaN never held)."""
    k = pd.Series(x).rank(method="first")
    n = k.notna().sum()
    return (k > n * (1 - frac)).values, (k <= n * frac).values


FACTORS = {"size (big-small)": "mve", "value (high-low bm)": "bm", "momentum (win-lose)": "mom12m",
           "sentiment (high-low)": "avg_sentiment"}


def factor_ls(ev: str, v: str) -> float:
    r = X(ev).ret_fwd_1.values
    b, s = extremes(X(ev)[v].values)
    return r[b].mean() - r[s].mean()


def candidates(ev: str) -> tuple[np.ndarray, list[str], int]:
    """All one-condition (48) and two-condition (AND / OR, two different variables) sides: names x rules matrix."""
    x = X(ev)
    one, lab, var = [], [], []
    for v in FACTORS.values():
        p = x[v].rank(pct=True).values
        for q in (5, 10, 15, 20, 30, 50):
            for hi in (True, False):
                with np.errstate(invalid="ignore"):
                    one.append(p > 1 - q / 100 if hi else p <= q / 100)
                lab.append(f"{v} {'top' if hi else 'bottom'} {q}%")
                var.append(v)
    A = np.array(one)
    i, j = np.array([(i, j) for i, j in itertools.combinations(range(len(A)), 2) if var[i] != var[j]]).T
    M = np.concatenate([A, A[i] & A[j], A[i] | A[j]])
    lab = lab + [f"{lab[a]} AND {lab[b]}" for a, b in zip(i, j)] + [f"{lab[a]} OR {lab[b]}" for a, b in zip(i, j)]
    return M, lab, len(A)


def search_positions() -> dict[str, dict]:
    """Best BUY side and best SELL side (they are separable in the objective) by the mean over the TRAIN previous months,
    with at least MIN_NAMES names in every training month; percentile thresholds are applied to the decision month."""
    first = (pd.Timestamp(MONTHS[0]) - pd.offsets.MonthEnd(TRAIN)).strftime("%Y-%m-%d")
    edge, n, C = [], [], {}
    all_m = month_ends(first, MONTHS[-1])
    for ev in all_m:
        M, lab, n1 = candidates(ev)
        r = X(ev).ret_fwd_1.values
        k = M.sum(1)
        n.append(k)
        edge.append((M @ (r - r.mean())) / np.maximum(k, 1))
        C[ev] = M
    edge, n = np.array(edge), np.array(n)
    out = {"search, 1 condition": {}, "search, 1-2 conditions": {}}
    for t, ev in enumerate(all_m[TRAIN:], TRAIN):
        tr = slice(t - TRAIN, t)
        ok = (n[tr] >= MIN_NAMES).all(0)
        m = np.where(ok, edge[tr].mean(0), np.nan)
        for name, upto in (("search, 1 condition", n1), ("search, 1-2 conditions", len(lab))):
            b, s = np.nanargmax(m[:upto]), np.nanargmin(m[:upto])
            out[name][ev] = (C[ev][b], C[ev][s], None, {"BUY": lab[b], "SELL": lab[s], "train": m[b] - m[s]})
    return out


def baselines() -> dict[str, dict]:
    first = (pd.Timestamp(MONTHS[0]) - pd.offsets.MonthEnd(TRAIN)).strftime("%Y-%m-%d")
    all_m = month_ends(first, MONTHS[-1])
    H = pd.DataFrame({k: [factor_ls(ev, v) for ev in all_m] for k, v in FACTORS.items()}, index=all_m)
    out = {k: {ev: (*extremes(X(ev)[v].values), None, {}) for ev in MONTHS} for k, v in FACTORS.items()}
    out["best trailing-12m factor"] = {}
    for t, ev in enumerate(all_m[TRAIN:], TRAIN):
        m = H.iloc[t - TRAIN:t].mean()
        k = m.abs().idxmax()
        b, s = extremes(X(ev)[FACTORS[k]].values)
        out["best trailing-12m factor"][ev] = (b, s, None, {}) if m[k] > 0 else (s, b, None, {})
    out["value+momentum composite"] = {ev: (*extremes((X(ev).bm + X(ev).mom12m).values), None, {}) for ev in MONTHS}
    out.update(search_positions())
    return out


# ------------------------------------------------------------------------------------------------- statistics
def sharpe(r, axis=-1):
    r = np.asarray(r, float)
    s = r.std(axis=axis, ddof=1)
    return np.sqrt(12) * r.mean(axis=axis) / np.where(s > 1e-12, s, np.nan)


def lo_se(r) -> float:
    """Analytic SE of the annualised Sharpe: iid (Lo 2002) with the skewness / kurtosis terms of Mertens (2002)."""
    r = np.asarray(r, float)
    s = r.mean() / r.std(ddof=1)
    g3, g4 = stats.skew(r), stats.kurtosis(r, fisher=False)
    return float(np.sqrt(12 * max(1 + s * s / 2 - s * g3 + s * s * (g4 - 3) / 4, 0) / len(r)))


def stationary_index(T: int, B: int, block: float, rng) -> np.ndarray:
    """Politis-Romano indices, B x T."""
    start, new = rng.integers(0, T, (B, T)), rng.random((B, T)) < 1 / block
    idx = start.copy()
    for t in range(1, T):
        idx[:, t] = np.where(new[:, t], start[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def newey_west(y, Z, lags: int = 2) -> tuple[np.ndarray, np.ndarray, float]:
    y, Z = np.asarray(y, float), np.column_stack([np.ones(len(y)), Z])
    b, *_ = np.linalg.lstsq(Z, y, rcond=None)
    u = Z * (y - Z @ b)[:, None]
    S = u.T @ u
    for l in range(1, lags + 1):
        G = u[l:].T @ u[:-l]
        S += (1 - l / (lags + 1)) * (G + G.T)
    Q = np.linalg.pinv(Z.T @ Z)
    T, k = Z.shape
    V = Q @ S @ Q * T / (T - k)
    e = y - Z @ b
    return b, np.sqrt(np.diag(V)), float(1 - e @ e / ((y - y.mean()) @ (y - y.mean())))


def power(delta: float, sd: float, T: float, alpha: float = 0.05) -> float:
    df, nc, c = T - 1, delta / sd * np.sqrt(T), stats.t.ppf(1 - alpha / 2, T - 1)
    return float(stats.nct.sf(c, df, nc) + stats.nct.cdf(-c, df, nc))


def min_detectable(sd: float, T: int, target: float = 0.8) -> float:
    lo, hi = 0.0, 10 * sd
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if power(mid, sd, T) < target else (lo, mid)
    return hi


def months_needed(delta: float, sd: float, target: float = 0.8) -> int:
    lo, hi = 3, 10 ** 6
    while lo < hi:
        mid = (lo + hi) // 2
        zpow = power(delta, sd, mid) if mid < 2000 else stats.norm.sf(1.96 - delta / sd * np.sqrt(mid))
        lo, hi = (mid + 1, hi) if zpow < target else (lo, mid)
    return lo


def holm(p: pd.Series) -> pd.Series:
    q = p.sort_values()
    return (q * np.arange(len(q), 0, -1)).cummax().clip(upper=1).reindex(p.index)


def turnover(P: dict) -> np.ndarray:
    """Traded notional per month: sum over both legs of |target - drifted holdings| (1 = one full side bought or sold)."""
    prev, out = {}, []
    for ev in sorted(P):
        x, (b, s) = X(ev), P[ev][:2]
        n, r = len(x), x.ret_fwd_1.values
        held = b.any() or s.any()
        legs = [k / k.sum() if k.any() else np.full(n, 1 / n) if held else np.zeros(n) for k in (b, s)]
        w = pd.Series(legs[0] - legs[1], index=x.ticker.values)
        out.append(w.sub(prev, fill_value=0).abs().sum() if len(prev) else w.abs().sum())
        drift = [l * (1 + r) / (l @ (1 + r)) if l.any() else l for l in legs]
        prev = pd.Series(drift[0] - drift[1], index=x.ticker.values)
    return np.array(out)


def null_ls(r: np.ndarray, sd: np.ndarray, b: np.ndarray, s: np.ndarray, B: int, rng) -> np.ndarray:
    """Long-short return of B random portfolios with, in every size decile, the same number of BUY names, SELL names and
    names on both sides as the real one (disjoint sides stay disjoint). An empty side is the universe."""
    tot = {1: np.zeros(B), -1: np.zeros(B)}
    for d in np.unique(sd[b | s]):
        m = sd == d
        pool, kb, ks, both = r[m], int((b & m).sum()), int((s & m).sum()), int((b & s & m).sum())
        order = pool[np.argsort(rng.random((B, len(pool)), dtype=np.float32), axis=1)]
        tot[1] += order[:, :kb].sum(1)
        tot[-1] += order[:, kb - both:kb - both + ks].sum(1)
    return (tot[1] / b.sum() if b.any() else r.mean()) - (tot[-1] / s.sum() if s.any() else r.mean())


def null_means(P: dict, B: int = N_NULL, seed: int = 0) -> np.ndarray:
    """B draws of the T-month mean long-short of size-matched random portfolios."""
    rng = np.random.default_rng(seed)
    acc = np.zeros(B)
    for ev in sorted(P):
        b, s = P[ev][:2]
        if b.any() or s.any():
            acc += null_ls(X(ev).ret_fwd_1.values, X(ev)["sd"].values, b, s, B, rng)
    return acc / len(P)


def percentile(x: float, null: np.ndarray) -> float:
    """Share of the null below x (ties count half), with the +1 correction so it is never 0 or 1."""
    return float(((null < x - 1e-12).sum() + 0.5 * (np.abs(null - x) <= 1e-12).sum() + 0.5) / (len(null) + 1))


def evaluate(args) -> tuple[dict, np.ndarray]:
    name, kind, P, F = args
    evs = sorted(P)
    T = len(evs)
    seed = zlib.crc32(name.encode())
    W = {ev: weights(*P[ev][:2]) for ev in evs}
    g = lambda c: np.array([W[ev] @ X(ev)[c].values for ev in evs])
    r, adj, adj5 = g("ret_fwd_1"), g("adj"), g("adj5")
    ex = []
    for ev in evs:
        x, (b, s) = X(ev), P[ev][:2]
        keep = ~x.entrant.values
        ex.append(weights(b[keep], s[keep]) @ x.ret_fwd_1.values[keep])
    to = turnover(P)
    net = r - COST * to
    rng = np.random.default_rng(seed)
    sb = sharpe(r[stationary_index(T, N_BOOT, BLOCK, rng)])
    sd = r.std(ddof=1)
    t = r.mean() / sd * np.sqrt(T)
    se = lo_se(r)
    tt = lambda v: (v.mean() / v.std(ddof=1) * np.sqrt(T)) if v.std(ddof=1) > 0 else np.nan
    Z = F.loc[evs]
    b4, se4, r2 = newey_west(r, Z.values)
    if r2 > 1 - 1e-9:                                                # a factor regressed on itself: no alpha to test
        b4, se4 = np.append(0.0, b4[1:]), np.full(5, np.nan)
    b1, se1, r2s = newey_west(r, Z[["size"]].values)
    if r2s > 1 - 1e-9:
        b1, se1 = np.append(0.0, b1[1:]), np.full(2, np.nan)
    null = null_means(P, seed=seed)
    pct = percentile(r.mean(), null)
    m = {"months": T, "months_error": sum(P[ev][2] is not None for ev in evs),
         "months_empty_side": sum((~P[ev][0].any()) or (~P[ev][1].any()) for ev in evs),
         "median_n_buy": np.median([P[ev][0].sum() for ev in evs]),
         "median_n_sell": np.median([P[ev][1].sum() for ev in evs]),
         "mean": r.mean(), "sd": sd, "t": t, "p_two_sided": 2 * stats.t.sf(abs(t), T - 1), "hit_rate": (r > 0).mean(),
         "sharpe": sharpe(r), "sharpe_boot_lo": np.nanpercentile(sb, 2.5), "sharpe_boot_hi": np.nanpercentile(sb, 97.5),
         "sharpe_se_analytic": se, "sharpe_analytic_lo": sharpe(r) - 1.96 * se, "sharpe_analytic_hi": sharpe(r) + 1.96 * se,
         "traded_notional_per_month": to[1:].mean(), "mean_net_10bp": net.mean(), "sharpe_net_10bp": sharpe(net),
         "alpha_4f": b4[0], "alpha_4f_t_nw": b4[0] / se4[0], "alpha_4f_p": 2 * stats.t.sf(abs(b4[0] / se4[0]), T - 5),
         **{f"beta_{c}": b for c, b in zip(Z.columns, b4[1:])}, "r2_4f": r2,
         "alpha_size_only": b1[0], "alpha_size_only_t_nw": b1[0] / se1[0],
         "skill_char": adj.mean(), "skill_char_t": tt(adj), "skill_char_p": 2 * stats.t.sf(abs(tt(adj)), T - 1),
         "style": (r - adj).mean(), "skill_char_5x3x3": adj5.mean(), "skill_char_5x3x3_t": tt(adj5),
         "null_mean": null.mean(), "null_sd": null.std(ddof=1), "null_pct": pct, "null_p_one_sided": 1 - pct,
         "min_detectable_mean_80pct": min_detectable(sd, T),
         "months_needed_0.5pct": months_needed(0.005, sd), "months_needed_1pct": months_needed(0.01, sd),
         "mean_ex_entrants": np.mean(ex), "t_ex_entrants": tt(np.array(ex))}
    if kind == "agent":
        saved = [P[ev][3]["long_short"] for ev in evs]
        m["mean_saved_in_oos_json"] = float(np.mean(saved))        # legacy variants were scored on the leaked panel
        seen = [P[ev][3].get("long_short_as_seen") for ev in evs]
        if any(v is not None for v in seen):
            m["mean_as_seen_by_agent"] = float(np.mean([v or 0.0 for v in seen]))
    return {"strategy": name, "kind": kind, **m}, r


def factors() -> pd.DataFrame:
    """Clean factor returns by decision month: equal-weighted universe and top-minus-bottom deciles (big-small, ...)."""
    evs = month_ends(MONTHS[0], MONTHS[-1])
    return pd.DataFrame({"market": [X(ev).ret_fwd_1.mean() for ev in evs],
                         **{n: [factor_ls(ev, v) for ev in evs] for n, v in
                            (("size", "mve"), ("value", "bm"), ("momentum", "mom12m"))}}, index=evs)


def main() -> pd.DataFrame:
    V, B, F = load_variants(), baselines(), factors()
    jobs = [(k, "agent", P, F) for k, P in V.items()] + [(k, "baseline", P, F) for k, P in B.items()]
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(evaluate, jobs))
    R = pd.DataFrame([m for m, _ in res]).set_index("strategy")
    series = {m["strategy"]: pd.Series(r, sorted(j[2])) for (m, r), j in zip(res, jobs)}
    ag = R.kind == "agent"
    for p in ("p_two_sided", "alpha_4f_p", "skill_char_p", "null_p_one_sided"):
        R.loc[ag, p + "_holm"] = holm(R.loc[ag, p])
    for ref, tag in (("size (big-small)", "size"), ("best trailing-12m factor", "trailing"),
                     ("search, 1-2 conditions", "search")):
        for k in R.index[ag]:                                        # paired difference on common months
            d = (series[k] - series[ref]).dropna()
            R.loc[k, f"minus_{tag}"] = d.mean()
            R.loc[k, f"minus_{tag}_t"] = d.mean() / d.std(ddof=1) * np.sqrt(len(d))
    tr = [v[3]["train"] for v in B["search, 1-2 conditions"].values()]
    R.loc["search, 1-2 conditions", "mean_in_training"] = np.mean(tr)
    R.loc["search, 1 condition", "mean_in_training"] = np.mean([v[3]["train"] for v in B["search, 1 condition"].values()])
    R.insert(0, "name", [NAMES.get(k, k) for k in R.index])
    tidy = R.reset_index().melt(["strategy", "name", "kind"], var_name="metric").dropna(subset=["value"])
    tidy["value"] = tidy.value.astype(float).round(6)
    tidy.to_csv(OUT, index=False)
    pd.set_option("display.width", 230, "display.max_columns", 50)
    pc = lambda c: (R[c] * 100).round(2)
    print("\nPerformance (clean data; means in % per month)")
    print(pd.DataFrame({"T": R.months, "err": R.months_error, "mean": pc("mean"), "t": R.t.round(2), "SR": R.sharpe.round(2),
                        "boot95": [f"[{a:.2f}, {b:.2f}]" for a, b in zip(R.sharpe_boot_lo, R.sharpe_boot_hi)],
                        "SE": R.sharpe_se_analytic.round(2), "hit": R.hit_rate.round(2), "trade": R.traded_notional_per_month.round(2),
                        "net": pc("mean_net_10bp"), "alpha4f": pc("alpha_4f"), "t.1": R.alpha_4f_t_nw.round(2),
                        "R2": R.r2_4f.round(2), "saved": pc("mean_saved_in_oos_json")}).to_string())
    print("\nSelection skill, power, multiplicity")
    print(pd.DataFrame({"skill": pc("skill_char"), "t": R.skill_char_t.round(2), "skill5x3x3": pc("skill_char_5x3x3"),
                        "style": pc("style"), "null_pct": R.null_pct.round(3), "Holm p(mean)": R.p_two_sided_holm.round(2),
                        "Holm p(null)": R.null_p_one_sided_holm.round(2), "MDE": pc("min_detectable_mean_80pct"),
                        "T(0.5%)": R["months_needed_0.5pct"].astype(int), "T(1%)": R.months_needed_1pct.astype(int),
                        "ex_entr": pc("mean_ex_entrants"), "-size": pc("minus_size"), "t.1": R.minus_size_t.round(2),
                        "-search": pc("minus_search"), "t.2": R.minus_search_t.round(2)}).to_string())
    print(f"\nwrote {OUT}")
    return R


# ------------------------------------------------------------------------------------------------- tests
def test() -> None:
    rng = np.random.default_rng(1)
    # 1. matched benchmark of the whole universe is zero in every month, for both grids
    z = max(abs(X(ev)[c].mean()) for ev in MONTHS for c in ("adj", "adj5"))
    print(f"[{'ok' if z < 1e-12 else 'FAIL'}] matched return of the universe: max |mean| = {z:.1e}")
    # 2. saved results: everything saved with a data_arm was scored on clean data and must reproduce exactly
    n = bad = 0
    for f in sorted(GRID.glob("*/*/oos.json")):
        o = json.loads(f.read_text())
        if "data_arm" not in o or f.parts[-3].startswith("_"):
            continue
        b, s, err = sides(o["eval_date"], o["BUY"], o["SELL"])
        x = X(o["eval_date"])
        ls = weights(b, s) @ x.ret_fwd_1.values
        same = abs(ls - o["long_short"]) < 1e-12 and (b.sum(), s.sum()) == (o["n_buy"], o["n_sell"])
        same &= abs(long_short(x.ret_fwd_1, pd.Series(b), pd.Series(s))["long_short"] - ls) < 1e-12
        n, bad = n + 1, bad + (not same)
    print(f"[{'ok' if not bad else 'FAIL'}] reproduces oos.json (long_short, names per side): {n - bad}/{n}")
    # 3. null: shuffle returns within size decile (no skill by construction, null distribution unchanged)
    P = {}
    for i, ev in enumerate(MONTHS):
        x = X(ev)
        P[ev] = ((x.mve > 1.2).values & (x.bm < 0.3).values, (x.mom12m < -1).values & ~(x.mve > 1.2).values)
    null, world = null_means(P, B=40000, seed=5), np.zeros(10000)
    for ev in MONTHS:
        r, sd, w = X(ev).ret_fwd_1.values, X(ev)["sd"].values, weights(*P[ev])
        for d in range(10):
            i = np.flatnonzero(sd == d)
            world += r[i][np.argsort(rng.random((len(world), len(i))), axis=1)] @ w[i]
    pct = np.searchsorted(np.sort(null), world / len(MONTHS)) / len(null)
    ks = stats.kstest(pct, "uniform")
    print(f"[{'ok' if ks.pvalue > 0.01 else 'FAIL'}] null percentiles uniform (10,000 skill-free worlds): "
          f"KS p = {ks.pvalue:.2f}, P(pct > 0.95) = {np.mean(pct > 0.95):.3f}")
    # 4. planted skill is detected
    P1 = {ev: (P[ev][0] & (X(ev).ret_fwd_1 > X(ev).ret_fwd_1.median()).values, P[ev][1]) for ev in MONTHS}
    p1 = percentile(np.mean([weights(*P1[e]) @ X(e).ret_fwd_1.values for e in MONTHS]), null_means(P1))
    print(f"[{'ok' if p1 > 0.99 else 'FAIL'}] planted skill: percentile {p1:.4f}")
    # 5. power formula against simulation; 6. coverage of the two Sharpe intervals at T = 19
    d = min_detectable(0.05, 19)
    s = rng.normal(d, 0.05, (20000, 19))
    pw = np.mean(np.abs(s.mean(1) / s.std(1, ddof=1) * 19 ** .5) > stats.t.ppf(.975, 18))
    print(f"[{'ok' if abs(pw - 0.8) < 0.01 else 'FAIL'}] simulated power at the minimum detectable mean: {pw:.3f}")
    n_mc, cov_b, cov_a = 400, 0, 0
    for _ in range(n_mc):
        r = rng.normal(0.02, 0.05, 19)
        true = 0.4 * 12 ** .5
        lo, hi = np.percentile(sharpe(r[stationary_index(19, 1000, BLOCK, rng)]), [2.5, 97.5])
        cov_b += lo <= true <= hi
        cov_a += abs(sharpe(r) - true) <= 1.96 * lo_se(r)
    print(f"[info] coverage of nominal 95% Sharpe intervals, T = 19: bootstrap {cov_b / n_mc:.2f}, analytic {cov_a / n_mc:.2f}")
    # 7. Newey-West recovers a known alpha; Holm on a textbook case; turnover of an unchanged universe book
    Z = rng.normal(size=(5000, 2))
    b, se, _ = newey_west(0.3 + Z @ [1, -2] + rng.normal(size=5000), Z)
    ok = abs(b[0] - 0.3) < 4 * se[0] and abs(se[0] * 5000 ** .5 - 1) < 0.05
    ok &= np.allclose(holm(pd.Series([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    print(f"[{'ok' if ok else 'FAIL'}] Newey-West and Holm")
    x0, x1 = X(MONTHS[0]), X(MONTHS[1])
    a, c = x0.ticker.isin(["AAPL"]).values, x1.ticker.isin(["AAPL"]).values
    p, q = x0.ticker.isin(["XOM"]).values, x1.ticker.isin(["XOM"]).values
    to = turnover({MONTHS[0]: (a, p), MONTHS[1]: (c, q)})
    flip = turnover({MONTHS[0]: (a, p), MONTHS[1]: (q, c)})
    print(f"[{'ok' if np.allclose(to, [2, 0]) and np.allclose(flip, [2, 4]) else 'FAIL'}] turnover: hold {to}, flip {flip}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    test() if ap.parse_args().test else main()
