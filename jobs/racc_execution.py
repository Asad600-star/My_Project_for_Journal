"""
RACC back-test under executable and horizon-aligned trading conventions.
========================================================================

The back-tests of jobs/racc_backtest.py and jobs/racc_sizing.py open a position at the
close from which the signal is computed and revise it every day. A real order can only
be filled later, and the loss controlled by RACC is defined on the five-day return. This
script repeats the back-test of the online threshold and the online size (same models,
thresholds, sizes, costs and periods) under five conventions:

  close / daily       position of day t earns C(t+1)/C(t) - 1        (published back-test)
  next open / daily   filled at the next open,  earns O(t+2)/O(t+1) - 1
  next close / daily  filled at the next close, earns C(t+2)/C(t+1) - 1
  close / 5 days      mean of the last five daily positions: one fifth of the capital is
                      opened every day and held for the five days of the controlled loss
  next open / 5 days  the same, filled at the next open

Nothing is selected or tuned here. Every combination is written to the output file.

Run:     python -m jobs.racc_execution        (needs the prospective rows, see jobs/racc_sizing.py)
Output:  artifacts/racc_execution.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import jobs.racc as racc
from jobs.racc import A, HORIZON, block, fit_racc, get_engine, split
from jobs.racc_backtest import ALPHAS, CALIB_END, FEE, SYMBOLS, TRAIN_END, TUNE_END, perf
from jobs.racc_sizing import PROSPECTIVE_END, SAMPLE_END, day_index, forms

POLICIES = {"threshold, online": "online threshold", "size, online": "online size"}
CONVENTIONS = [("close", 1), ("next open", 1), ("next close", 1), ("close", HORIZON), ("next open", HORIZON)]


def execution_returns(prices):
    """Return earned by the position decided at the close of day t, per instrument.
    A return that needs a price after the last day is zero, as in the published back-test."""
    g = prices.sort_values("date").groupby("symbol")
    o, c = (lambda k: g["open"].shift(-k)), (lambda k: g["close"].shift(-k))
    return pd.DataFrame({"close": c(1) / c(0) - 1.0, "next open": o(2) / o(1) - 1.0,
                         "next close": c(2) / c(1) - 1.0}).fillna(0.0).reindex(prices.index)


def overlapping(pos, hold):
    """Position when 1/hold of the capital is opened every day and kept for `hold` days."""
    padded = np.vstack([np.zeros((hold - 1, pos.shape[1])), pos])
    return np.mean([padded[hold - 1 - i:len(padded) - i] for i in range(hold)], axis=0)


def run(data, feat, start, end, label):
    tr, tu, ca, _ = split(data, TRAIN_END, TUNE_END, CALIB_END)
    te = block(data, after=CALIB_END, upto=end, purge=False)
    days, day = day_index(te)
    col = te["symbol"].map({x: i for i, x in enumerate(SYMBOLS)}).values

    def grid(x):
        g = np.full((len(days), len(SYMBOLS)), np.nan); g[day, col] = x
        return g

    returns = {k: grid(v.values) for k, v in execution_returns(te[["date", "symbol", "open", "close"]]).items()}
    # days on which an instrument has no row are left out, as in the published back-test
    sel = (days >= np.datetime64(start)) & np.isfinite(returns["close"]).all(axis=1)
    rows = []
    for lam in (0.5, 1.0):
        m = fit_racc(tr, tu, feat, lam=lam)
        s_ca, _, l_ca = m.score(ca)
        s_te, _, l_te = m.score(te)
        S = grid(s_te)
        todo = [("ungated", np.nan, np.ones(len(te)))]
        for al in ALPHAS:
            f = forms(s_ca, l_ca, s_te, l_te, day, al)
            todo += [(POLICIES[k], al, f[k]) for k in POLICIES]
        for name, al, e in todo:
            target = (np.sign(S) * grid(e))[sel]
            for fill, hold in CONVENTIONS:
                pos = overlapping(target, hold)
                turn = np.abs(np.diff(np.vstack([np.zeros(len(SYMBOLS)), pos]), axis=0))
                sh, dd, tot, _ = perf((pos * returns[fill][sel] - FEE * turn).mean(axis=1))
                rows.append(dict(period=label, days=int(sel.sum()), fill=fill, holding_days=hold, lam=lam, policy=name,
                                 alpha=al, exposure=round(float(np.abs(pos).mean()), 3), turnover=round(float(turn.mean()), 4),
                                 sharpe=round(sh, 2), max_drawdown=round(dd, 3), total_return=round(tot, 3)))
    return rows


def main():
    rows = []
    for end, start, label in ((SAMPLE_END, "2024-01-01", "2024-01 to 2026-06"), (PROSPECTIVE_END, "2026-06-02", "after the sample")):
        racc.END_DATE = end
        data, feat = racc.build_pool(get_engine())
        rows += run(data, feat, start, end, label)
    res = pd.DataFrame(rows)
    res.to_csv(A / "racc_execution.csv", index=False)
    pd.set_option("display.width", 200)
    for label, g in res.groupby("period", sort=False):
        g = g.assign(cell=g.max_drawdown.map("{:.3f}".format) + " / " + g.total_return.map("{:+.3f}".format) + " / " + g.sharpe.map("{:.2f}".format))
        print(f"\n=== {label}: drawdown / return / Sharpe ===")
        print(g.pivot(index=["lam", "alpha", "policy"], columns=["holding_days", "fill"], values="cell").to_string())
    p = res[res.policy != "ungated"].pivot(index=["period", "fill", "holding_days", "lam", "alpha"], columns="policy", values="max_drawdown")
    print("\nsmaller drawdown of the online size:", int((p["online size"] > p["online threshold"]).sum()), "of", len(p))
    print((p["online size"] > p["online threshold"]).groupby(level=["period", "holding_days", "fill"]).sum().to_string())


if __name__ == "__main__":
    main()
