"""
Coverage of the five-day Value-at-Risk of the risk module (Section 4.6, Equation 25).

VaR = z * sigma * sqrt(5) is compared with the realised five-day return on the
walk-forward test days: the exceedance rate is the share of days on which the loss
is larger than the VaR. The target of the volatility models (Equation 8) divides by
k = 5 and is centred on the five-day mean, so on average it holds (k-1)/k of the
daily variance; the second row of every model multiplies the VaR by sqrt(k/(k-1)).

Input:  artifacts/volatility_daily_k5.csv.gz, data/market_ohlcv_snapshot.csv
Output: artifacts/var_coverage.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
K = 5
LEVELS = {1.645: 0.05, 1.96: 0.025, 2.33: 0.01}
MODELS = {"H_ECON": "H-ECON-ET", "ECON": "ECON", "GARCH": "GARCH(1,1)", "ET": "ExtraTrees"}


def exceedance(ret, sigma, z, k=K, corrected=False):
    """Share of days with ret < -VaR; `corrected` applies the sqrt(k/(k-1)) factor."""
    scale = np.sqrt(k) * (np.sqrt(k / (k - 1)) if corrected else 1.0)
    return float(np.mean(np.asarray(ret) < -z * np.asarray(sigma) * scale))


def load_test_days():
    """One forecast per instrument and test day (the most recent fold, as in the daily
    Diebold-Mariano tests) joined with the realised five-day simple return."""
    f = pd.read_csv(ART / "volatility_daily_k5.csv.gz", parse_dates=["date"])
    f = (f[f["split"] == "test"].sort_values(["symbol", "date", "fold"])
         .drop_duplicates(["symbol", "date"], keep="last"))
    px = pd.read_csv(ROOT / "data" / "market_ohlcv_snapshot.csv", parse_dates=["date"])
    px = px[px["symbol"].isin(f["symbol"].unique())].sort_values(["symbol", "date"])
    px["ret"] = px.groupby("symbol")["close"].transform(lambda c: c.shift(-K) / c - 1.0)
    d = f.merge(px[["symbol", "date", "ret"]], on=["symbol", "date"], how="left")
    assert d["ret"].notna().all(), "a test day has no realised five-day return"
    return d


def main():
    d = load_test_days()
    print(f"[INFO] {len(d)} test days, {d['symbol'].nunique()} instruments, "
          f"{d['date'].min().date()} to {d['date'].max().date()}")
    rows = []
    for col, name in MODELS.items():
        for corrected in (False, True):
            r = {"model": name, "corrected": corrected, "n": len(d)}
            for z, nominal in LEVELS.items():
                r[f"exceed_{nominal}"] = round(exceedance(d["ret"], d[col], z, corrected=corrected), 4)
            by = [exceedance(g["ret"], g[col], 1.645, corrected=corrected) for _, g in d.groupby("symbol")]
            r["min_instrument_0.05"], r["max_instrument_0.05"] = round(min(by), 4), round(max(by), 4)
            rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(ART / "var_coverage.csv", index=False)
    print(out.to_string(index=False))
    print("[OK] Saved: artifacts/var_coverage.csv")


if __name__ == "__main__":
    main()
