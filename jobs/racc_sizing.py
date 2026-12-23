"""
RACC as a position-sizing rule, and a prospective test on new data.
===================================================================

The threshold form of RACC (jobs/racc.py) trades the full position or nothing. The
exposure-matched control of jobs/racc_controls.py shows that a smaller constant
position reduces the drawdown further. The sizing form uses the same conformal
argument with another decision variable: every position is multiplied by a size
w in [0, 1]. The loss w * l is non-increasing in 1 - w, bounded by B and zero at
w = 0, so conformal risk control applies without change.

  static : w = max{w in W : (w * sum(l_i) + B) / (n + 1) <= alpha}, 0 if none
  online : w_j = clip(u_j, 0, 1), u_j = min(1, u_{j-1} - GAMMA * (R_{j-d} - alpha))

R_j is the realised loss per decision of day j (position size times the mean loss).
With t = 1 - u and M = 1 the proof of Proposition 2 gives, for any sequence,
  mean(R) <= alpha + (u_1 / GAMMA + 2 d B) / T,
and the cap u_j <= 1 can only lower the exposure.

Design fixed before the new data were used: GAMMA = 0.05, d = 6, alpha = 0.30 and
0.45, lambda = 0.5 and 1.0, all taken from the threshold form.

Sections
  A. risk control of both forms in the three test periods of the paper
  B. back-test of both forms, 2024-01-01 to 2026-06-01
  C. prospective test on the 140 trading days after the sample (2 June to
     18 December 2026): models, calibrator and thresholds frozen as in the paper
  D. Platt scaling instead of the isotonic calibrator
  E. rule base refreshed every month on the outputs of the model

Run (needs data/market_ohlcv_prospective.csv in the database, see --load):
    python -m jobs.racc_sizing --load      # adds the new rows, then rebuild the features
    python -m jobs.build_features
    python -m jobs.racc_sizing
Outputs: artifacts/racc_sizing_levels.csv, racc_sizing_backtest.csv, racc_prospective.csv,
         racc_calibrator.csv, rule_refresh.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

import jobs.racc as racc
from jobs.racc import A, B, EPS, SEED, block, crc_threshold, fit_racc, get_engine, online_thresholds, split
from jobs.racc_backtest import ALPHAS as BT_ALPHAS, CALIB_END, FEE, GAMMA, LAG, SYMBOLS, TRAIN_END, TUNE_END, perf
from jobs.racc_regime_stress import ALPHAS, SCENARIOS

SAMPLE_END = "2026-06-01"
PROSPECTIVE_END = "2026-12-18"
NEW_ROWS = Path(__file__).resolve().parents[1] / "data" / "market_ohlcv_prospective.csv"
W_GRID = np.round(np.arange(0.0, 1.0001, 0.001), 3)      # grid of sizes, independent of the data


def crc_size(loss, alpha, grid=W_GRID):
    """Largest position size whose conformal risk bound is at most alpha (0 if none)."""
    n = len(loss)
    ok = (grid * float(np.sum(loss)) + B) / (n + 1) <= alpha
    return float(grid[ok].max()) if ok.any() else 0.0


def online_sizes(day_loss, alpha, w1, gamma=GAMMA, lag=LAG):
    """Position size of every day; day_loss[j] is the mean loss of a full position on day j."""
    u, size = float(w1), np.empty(len(day_loss))
    for j in range(len(day_loss)):
        if j - lag >= 0:
            u = min(1.0, u - gamma * (size[j - lag] * day_loss[j - lag] - alpha))
        size[j] = min(1.0, max(0.0, u))
    return size


def day_index(part):
    days = np.unique(part["date"].values)
    return days, np.searchsorted(days, part["date"].values)


def day_mean(x, day):
    return np.bincount(day, weights=x) / np.bincount(day)


def load_new_rows():
    from sqlalchemy import create_engine
    import os
    from jobs.load_snapshot import UPSERT
    df = pd.read_csv(NEW_ROWS)
    with create_engine(os.environ["DATABASE_URL"]).begin() as con:
        con.execute(UPSERT, df.to_dict("records"))
    print(f"{len(df)} rows added ({df['date'].min()} .. {df['date'].max()})")


# ─────────────────────────────────────────────────────────────────────
#  A. Risk control of the sizing form
# ─────────────────────────────────────────────────────────────────────
def forms(s_ca, l_ca, s_te, l_te, day, al):
    """Exposure of every decision under the four policies."""
    t = crc_threshold(np.abs(s_ca), l_ca, al)
    w = crc_size(l_ca, al)
    return {"threshold, static": (np.abs(s_te) >= t).astype(float),
            "threshold, online": online_thresholds(day, np.abs(s_te), l_te, al, t, GAMMA, LAG)[0].astype(float),
            "size, static": np.full(len(s_te), w),
            "size, online": online_sizes(day_mean(l_te, day), al, w)[day]}


def levels(data, feat):
    rows = []
    for name, tr_end, ca_end, te_s, te_e in SCENARIOS:
        tr, tu, ca, _ = split(data, tr_end, f"{pd.to_datetime(ca_end).year}-06-30", ca_end)
        te = block(data, after=pd.to_datetime(te_s) - pd.Timedelta(days=1), upto=te_e, purge=False)
        m = fit_racc(tr, tu, feat)
        s_ca, _, l_ca = m.score(ca)
        s_te, _, l_te = m.score(te)
        days, day = day_index(te)
        for al in ALPHAS:
            w1 = crc_size(l_ca, al)
            for form, e in forms(s_ca, l_ca, s_te, l_te, day, al).items():
                r = float(np.mean(e * l_te))
                if form == "size, online":
                    assert day_mean(e * l_te, day).mean() <= al + (w1 / GAMMA + 2 * LAG * B) / len(days) + 1e-12
                rows.append(dict(scenario=name, form=form, alpha=float(al), exposure=round(float(e.mean()), 4),
                                 risk=round(r, 4), excess=round(r - al, 4)))
    res = pd.DataFrame(rows)
    res.to_csv(A / "racc_sizing_levels.csv", index=False)
    g = res.groupby(["scenario", "form"]).agg(held=("excess", lambda x: round(float((x <= 0).mean()), 2)),
                                              max_excess=("excess", "max"),
                                              mean_abs_gap=("excess", lambda x: round(float(x.abs().mean()), 4)))
    print("\n=== A. RISK CONTROL, 16 LEVELS ===")
    print(g.to_string())
    print(res[np.isclose(res.alpha, 0.30)].to_string(index=False))


# ─────────────────────────────────────────────────────────────────────
#  B, C. Back-test and prospective test
# ─────────────────────────────────────────────────────────────────────
def matrices(te, s, days, day):
    col = te["symbol"].map({x: i for i, x in enumerate(SYMBOLS)}).values
    S = np.full((len(days), len(SYMBOLS)), np.nan); fwd = S.copy()
    S[day, col] = s
    fwd[day, col] = te.sort_values("date").groupby("symbol")["return_1d"].shift(-1).fillna(0.0).loc[te.index].values
    return S, fwd, col


def backtest(data, feat, start, end, out, title):
    """Both forms with the models of the paper. The online state always starts on
    2024-01-01, so a later window continues the paths of the published test."""
    tr, tu, ca, _ = split(data, TRAIN_END, TUNE_END, CALIB_END)
    te = block(data, after=CALIB_END, upto=end, purge=False)
    days, day = day_index(te)
    sel = days >= np.datetime64(start)
    rows = []
    for lam in (0.5, 1.0):
        m = fit_racc(tr, tu, feat, lam=lam)
        s_ca, _, l_ca = m.score(ca)
        s_te, _, l_te = m.score(te)
        S, fwd, col = matrices(te, s_te, days, day)
        keep = np.isfinite(S).all(axis=1) & sel
        inside = sel[day]

        def run(name, al, e):
            E = np.full(S.shape, np.nan); E[day, col] = e
            pos = (np.sign(S) * E)[keep]
            turn = np.abs(np.diff(np.vstack([np.zeros(len(SYMBOLS)), pos]), axis=0))
            sh, dd, tot, _ = perf((pos * fwd[keep] - FEE * turn).mean(axis=1))
            rows.append(dict(lam=lam, policy=name, alpha=al, exposure=round(float(np.abs(pos).mean()), 3),
                             risk=round(float(np.mean((e * l_te)[inside])), 4), sharpe=round(sh, 2),
                             max_drawdown=round(dd, 3), total_return=round(tot, 3)))

        run("ungated", np.nan, np.ones(len(te)))
        for al in BT_ALPHAS:
            for form, e in forms(s_ca, l_ca, s_te, l_te, day, al).items():
                run(form, al, e)
        rows.append(dict(lam=lam, policy="direction AUC", alpha=np.nan,
                         risk=round(float(roc_auc_score(te["target_direction"][inside], s_te[inside])), 3)))
    bh = fwd[keep].copy(); bh[0] -= FEE
    sh, dd, tot, _ = perf(bh.mean(axis=1))
    rows.append(dict(lam=np.nan, policy="buy and hold", alpha=np.nan, exposure=1.0, sharpe=round(sh, 2),
                     max_drawdown=round(dd, 3), total_return=round(tot, 3)))
    res = pd.DataFrame(rows); res.insert(0, "days", int(keep.sum()))
    res.to_csv(A / out, index=False)
    print(f"\n=== {title} ({int(keep.sum())} days) ===")
    print(res.to_string(index=False))


# ─────────────────────────────────────────────────────────────────────
#  D. Platt scaling instead of isotonic calibration
# ─────────────────────────────────────────────────────────────────────
def calibrator_check(data, feat):
    rows = []
    for name, tr_end, ca_end, te_s, te_e in SCENARIOS:
        tr, tu, ca, _ = split(data, tr_end, f"{pd.to_datetime(ca_end).year}-06-30", ca_end)
        te = block(data, after=pd.to_datetime(te_s) - pd.Timedelta(days=1), upto=te_e, purge=False)
        m = fit_racc(tr, tu, feat, lam=1.0)
        raw = m.clf.decision_function
        platt = LogisticRegression(C=1e6, max_iter=1000).fit(raw(tu[feat].values).reshape(-1, 1), tu["target_direction"])
        days, day = day_index(te)
        for cal in ("isotonic", "Platt"):
            def p(part):
                return (m.parts(part)[0] if cal == "isotonic"
                        else platt.predict_proba(raw(part[feat].values).reshape(-1, 1))[:, 1])

            def sl(part):
                q = p(part); s = q - 0.5
                d = np.where(s < 0, -1.0, 1.0)
                return s, np.clip(np.maximum(0.0, -d * part["target_return_kd"].values)
                                  / np.maximum(m.parts(part)[2], EPS), 0, B)

            s_ca, l_ca = sl(ca); s_te, l_te = sl(te)
            q, y = p(te), te["target_direction"].values
            bins = np.clip((q * 10).astype(int), 0, 9)
            ece = sum(abs(y[bins == b].mean() - q[bins == b].mean()) * np.mean(bins == b) for b in np.unique(bins))
            ex = {f: [float(np.mean(forms(s_ca, l_ca, s_te, l_te, day, al)[f] * l_te)) - al for al in ALPHAS]
                  for f in ("threshold, static", "threshold, online", "size, online")}
            rows.append(dict(scenario=name, calibrator=cal, ece=round(float(ece), 3),
                             brier=round(float(np.mean((q - y) ** 2)), 4), distinct_scores=len(np.unique(s_ca)),
                             **{f"max_excess {k}": round(max(v), 4) for k, v in ex.items()}))
    res = pd.DataFrame(rows)
    res.to_csv(A / "racc_calibrator.csv", index=False)
    print("\n=== D. ISOTONIC AGAINST PLATT CALIBRATION ===")
    print(res.to_string(index=False))


# ─────────────────────────────────────────────────────────────────────
#  E. Rule base refreshed on the outputs of the model
# ─────────────────────────────────────────────────────────────────────
def rule_refresh(data, feat, refresh=21, window=252):
    """The explanation of the model needs no future labels: the features and the outputs
    of the model are known on the decision day. Every `refresh` trading days a tree with
    the settings of the published rule base is fitted to the sign of the signal on the
    last `window` days and explains the following `refresh` days."""
    tr, tu, _, _ = split(data, TRAIN_END, TUNE_END, CALIB_END)
    m = fit_racc(tr, tu, feat)
    allrows = data[data["date"] <= pd.to_datetime(PROSPECTIVE_END)].copy()
    allrows["sgn"] = np.sign(m.score(allrows)[0])
    days = np.unique(allrows["date"].values)
    rows = []
    for j in range(int(np.searchsorted(days, np.datetime64("2024-01-01"))), len(days), refresh):
        fit = allrows[(allrows["date"] >= days[j - window]) & (allrows["date"] < days[j])]
        new = allrows[(allrows["date"] >= days[j]) & (allrows["date"] <= days[min(j + refresh, len(days)) - 1])]
        t = DecisionTreeClassifier(max_depth=7, min_samples_leaf=80, random_state=SEED).fit(fit[feat].values, fit["sgn"])
        major = fit["sgn"].mode().iloc[0]
        rows.append(dict(start=str(days[j])[:10], rules=int(t.get_n_leaves()), n=len(new),
                         fidelity=float((t.predict(new[feat].values) == new["sgn"]).mean()),
                         majority=float((new["sgn"] == major).mean())))
    res = pd.DataFrame(rows)
    res.round(4).to_csv(A / "rule_refresh.csv", index=False)
    old, new = res[res.start <= SAMPLE_END], res[res.start > SAMPLE_END]
    print("\n=== E. MONTHLY RULE BASE FITTED TO THE SIGNAL ===")
    for lab, r in (("2024-01 to 2026-06", old), ("after the sample", new)):
        print(f"{lab}: fidelity {np.average(r.fidelity, weights=r.n):.3f} (min {r.fidelity.min():.3f}), "
              f"majority class {np.average(r.majority, weights=r.n):.3f}, rules {r.rules.mean():.1f}, refits {len(r)}")


def main():
    if "--load" in sys.argv:
        return load_new_rows()
    racc.END_DATE = SAMPLE_END                         # the sample of the paper
    data, feat = racc.build_pool(get_engine())
    levels(data, feat)
    backtest(data, feat, "2024-01-01", SAMPLE_END, "racc_sizing_backtest.csv", "B. BACK-TEST 2024-01 to 2026-06")
    calibrator_check(data, feat)
    racc.END_DATE = PROSPECTIVE_END                    # the sample and the 140 days after it
    data, feat = racc.build_pool(get_engine())
    backtest(data, feat, "2026-06-02", PROSPECTIVE_END, "racc_prospective.csv", "C. PROSPECTIVE TEST")
    rule_refresh(data, feat)


if __name__ == "__main__":
    main()
