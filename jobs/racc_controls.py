"""
Control experiments for RACC and the rule layer.
================================================

Four checks that a risk-control claim should survive (Section 5.6 of the paper):

A. Per-level risk. For every risk level and test period: coverage, realised loss per
   decision, mean loss per executed trade, and the loss per decision of a policy that
   abstains at random with the same coverage (coverage times the mean loss of acting
   on every signal).
B. Exposure-matched back-test. Every RACC policy is compared with (i) the ungated
   signal scaled to the same average exposure, and (ii) the same abstention pattern
   shifted in time against the signal, which keeps its coverage, its clustering and
   its turnover but removes its timing. All circular shifts of at least one month
   are used, so the comparison has no random draw.
C. RACC on the deployed models. The pooled logistic model and the pooled ExtraTrees
   forecast are replaced by the per-instrument HYBRID_VOTING ensemble and the
   per-instrument H-ECON-ET volatility of the daily system, under the same
   chronological protocol (train / tune / calibrate / test).
D. Rule layer. Agreement of the published rules with the RACC signal, fidelity of a
   surrogate tree fitted to the signal itself, and the rule tree refitted with
   price-level features divided by the closing price.

Run:
    python -m jobs.racc_controls
Outputs: artifacts/racc_levels.csv, artifacts/racc_exposure_matched.csv,
         artifacts/racc_deployed_models.csv, artifacts/rule_fidelity.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from jobs.econometric_baselines import garch_daily
from jobs.racc import (A, B, EPS, SEED, block, build_pool, crc_threshold, fit_racc, get_engine,
                       online_thresholds, split)
from jobs.racc_backtest import ALPHAS as BT_ALPHAS, CALIB_END, FEE, GAMMA, LAG, SYMBOLS, TRAIN_END, TUNE_END, perf
from jobs.racc_regime_stress import ALPHAS, SCENARIOS, run_scenario
from jobs.train_baseline import get_model_by_name
from jobs.volatility_models import GRID, et, gjr_daily, ols_forecast, range_features, rmse

MIN_SHIFT = 21                       # smallest shift of the abstention pattern (trading days)
# features measured in price units; dividing them by the close removes the price level
PRICE_UNITS = ["open", "high", "low", "close", "sma_5", "sma_10", "sma_20", "ema_12", "ema_26",
               "macd", "macd_signal", "macd_hist", "atr_14"]


# ─────────────────────────────────────────────────────────────────────
#  A. Per-level risk and random abstention with the same coverage
# ─────────────────────────────────────────────────────────────────────
def level_table(data, feat):
    out = []
    for name, tr_end, ca_end, te_s, te_e in SCENARIOS:
        *_, g = run_scenario(data, feat, tr_end, ca_end, te_s, te_e)
        for pol, cov, risk in (("static", "coverage", "realised"), ("adaptive", "coverage_ad", "realised_ad"),
                               ("online", "coverage_on", "realised_on")):
            out.append(pd.DataFrame(dict(
                scenario=name, policy=pol, alpha=g["alpha"], coverage=g[cov].round(4), risk=g[risk].round(4),
                excess=(g[risk] - g["alpha"]).round(4),
                loss_per_trade=(g[risk] / g[cov].where(g[cov] > 0)).round(4),
                loss_act_always=g["loss_all"].round(4),
                risk_random_abstention=(g[cov] * g["loss_all"]).round(4))))
    res = pd.concat(out, ignore_index=True)
    res.to_csv(A / "racc_levels.csv", index=False)
    print("\n=== A. ONLINE RACC AGAINST RANDOM ABSTENTION (same coverage) ===")
    on = res[(res.policy == "online") & res.alpha.isin([0.30, 0.45])]
    print(on.to_string(index=False))
    return res


# ─────────────────────────────────────────────────────────────────────
#  B. Exposure-matched back-test
# ─────────────────────────────────────────────────────────────────────
def portfolio(pos, fwd):
    """Daily portfolio return: equal weights, FEE per unit of position change."""
    turn = np.abs(np.diff(np.vstack([np.zeros(pos.shape[1]), pos]), axis=0))
    return (pos * fwd - FEE * turn).mean(axis=1)


def exposure_matched(data, feat):
    tr, tu, ca, te = split(data, TRAIN_END, TUNE_END, CALIB_END)
    days = np.unique(te["date"].values)
    rows = []
    for lam in (0.5, 1.0):
        m = fit_racc(tr, tu, feat, lam=lam)
        s_ca, _, l_ca = m.score(ca)
        s_te, _, l_te = m.score(te)
        day = np.searchsorted(days, te["date"].values)
        col = te["symbol"].map({s: i for i, s in enumerate(SYMBOLS)}).values
        S = np.full((len(days), len(SYMBOLS)), np.nan); fwd = S.copy()
        S[day, col] = s_te
        nxt = te.sort_values("date").groupby("symbol")["return_1d"].shift(-1).fillna(0.0)    # next-day return
        fwd[day, col] = nxt.loc[te.index].values
        common = np.isfinite(S).all(axis=1)                       # days on which every instrument trades
        S, fwd = S[common], fwd[common]
        base = np.sign(S)
        for al in BT_ALPHAS:
            t0 = crc_threshold(np.abs(s_ca), l_ca, al)
            thr = {"static": np.full(len(S), t0),
                   "online": online_thresholds(day, np.abs(s_te), l_te, al, t0, GAMMA, LAG)[1][common]}
            for form, t in thr.items():
                mask = np.abs(S) >= t[:, None]
                cov = float(mask.mean())
                sh, dd, tot, _ = perf(portfolio(base * mask, fwd))
                ssh, sdd, stot, _ = perf(portfolio(base * cov, fwd))
                shifts = np.arange(MIN_SHIFT, len(S) - MIN_SHIFT + 1)
                q = np.array([perf(portfolio(base * np.roll(mask, k, axis=0), fwd))[:3] for k in shifts])
                rows.append(dict(lam=lam, alpha=al, form=form, exposure=round(cov, 3),
                                 sharpe=round(sh, 2), max_drawdown=round(dd, 3), total_return=round(tot, 3),
                                 scaled_sharpe=round(ssh, 2), scaled_max_drawdown=round(sdd, 3),
                                 scaled_total_return=round(stot, 3), n_shifts=len(shifts),
                                 shifted_median_drawdown=round(float(np.median(q[:, 1])), 3),
                                 shifted_median_return=round(float(np.median(q[:, 2])), 3),
                                 share_shifts_smaller_drawdown=round(float((q[:, 1] >= dd).mean()), 3),
                                 share_shifts_higher_return=round(float((q[:, 2] >= tot).mean()), 3)))
    res = pd.DataFrame(rows)
    res.to_csv(A / "racc_exposure_matched.csv", index=False)
    print("\n=== B. EXPOSURE-MATCHED BACK-TEST (held-out 2024-2026) ===")
    print(res.to_string(index=False))
    return res


# ─────────────────────────────────────────────────────────────────────
#  C. RACC on the deployed models
# ─────────────────────────────────────────────────────────────────────
def deployed_scores(data, feat, train_end, tune_end):
    """Raw HYBRID_VOTING probability and H-ECON-ET volatility of every row, per instrument.

    Every component is fitted on rows whose label is known by train_end; the blend
    weight of H-ECON-ET is chosen on the tuning block."""
    p, sig = pd.Series(np.nan, index=data.index), pd.Series(np.nan, index=data.index)
    te_, tu_ = pd.to_datetime(train_end), pd.to_datetime(tune_end)
    for _, g in data.groupby("symbol"):
        g = g.sort_values("date")
        in_tr = (g["date"] <= te_).values
        lab = np.flatnonzero(in_tr & (g["label_end"] <= te_).values)
        tun = np.flatnonzero((g["date"] > te_).values & (g["label_end"] <= tu_).values)
        X, y, r = g[feat].values, g["target_vol_kd"].values, g["log_return"].values
        n_tr = int(in_tr.sum())
        clf, _ = get_model_by_name("direction", "HYBRID_VOTING")
        p.loc[g.index] = clf.fit(X[lab], g["target_direction"].values[lab]).predict_proba(X)[:, 1]
        pos = {"train": lab, "all": np.arange(len(g))}
        base = np.mean([ols_forecast(F, pos, y[lab])["all"] for F in (
            garch_daily(r[:n_tr], r, n_tr).reshape(-1, 1), gjr_daily(r[:n_tr], r, n_tr).reshape(-1, 1),
            range_features(g))], axis=0)
        b = np.clip(base, 1e-6, None)
        ml = et().fit(X[lab], y[lab] / b[lab]).predict(X) * b
        w = GRID[int(np.argmin([rmse(y[tun], a * b[tun] + (1 - a) * ml[tun]) for a in GRID]))]
        sig.loc[g.index] = w * b + (1 - w) * ml
    return p, sig


def deployed_models(data, feat):
    rows = []
    for name, tr_end, ca_end, te_s, te_e in SCENARIOS:
        tune_end = f"{pd.to_datetime(ca_end).year}-06-30"
        _, tu, ca, _ = split(data, tr_end, tune_end, ca_end)
        te = block(data, after=pd.to_datetime(te_s) - pd.Timedelta(days=1), upto=te_e, purge=False)
        p, sig = deployed_scores(data[data["date"] <= pd.to_datetime(te_e)], feat, tr_end, tune_end)
        iso = IsotonicRegression(out_of_bounds="clip").fit(p.loc[tu.index], tu["target_direction"].values)

        def score(part):
            s = iso.predict(p.loc[part.index]) - 0.5
            d = np.where(s < 0, -1.0, 1.0)
            loss = np.clip(np.maximum(0.0, -d * part["target_return_kd"].values)
                           / np.maximum(sig.loc[part.index].values, EPS), 0, B)
            return s, loss

        s_ca, l_ca = score(ca)
        s_te, l_te = score(te)
        day = np.searchsorted(np.unique(te["date"].values), te["date"].values)
        st, on, cov = [], [], []
        for al in ALPHAS:
            t = crc_threshold(np.abs(s_ca), l_ca, al)
            st.append(float(np.mean(l_te * (np.abs(s_te) >= t))) - al)
            a_on = online_thresholds(day, np.abs(s_te), l_te, al, t, GAMMA, LAG)[0]
            on.append(float(np.mean(l_te * a_on)) - al)
            cov.append(float(a_on.mean()))
        i30 = int(np.argmin(np.abs(ALPHAS - 0.30)))
        rows.append(dict(scenario=name, n_test=len(te),
                         auc=round(float(roc_auc_score(te["target_direction"], p.loc[te.index])), 3),
                         held_static=round(float(np.mean(np.array(st) <= 0)), 2),
                         held_online=round(float(np.mean(np.array(on) <= 0)), 2),
                         max_excess_static=round(max(st), 4), max_excess_online=round(max(on), 4),
                         mean_abs_gap_online=round(float(np.mean(np.abs(on))), 4),
                         **{"risk_static@0.3": round(st[i30] + 0.30, 4), "risk_online@0.3": round(on[i30] + 0.30, 4),
                            "cov_online@0.3": round(cov[i30], 3)}))
    res = pd.DataFrame(rows)
    res.to_csv(A / "racc_deployed_models.csv", index=False)
    print("\n=== C. RACC WITH HYBRID_VOTING AND H-ECON-ET ===")
    print(res.to_string(index=False))
    return res


# ─────────────────────────────────────────────────────────────────────
#  D. Rule layer
# ─────────────────────────────────────────────────────────────────────
def rule_tree():
    return DecisionTreeClassifier(max_depth=7, min_samples_leaf=80, random_state=SEED)


def rule_fidelity(data, feat):
    tr, tu, _, te = split(data, TRAIN_END, TUNE_END, CALIB_END)
    m = fit_racc(tr, tu, feat)
    s_te = np.sign(m.score(te)[0])
    act = m.tree.predict(te[feat].values)                         # 0 = a1 up, 1 = a2, 2 = a3 down
    takes = act != 1
    agree = float((np.where(act[takes] == 0, 1, -1) == s_te[takes]).mean())

    # surrogate: a tree of the same settings fitted to the sign of the signal itself
    fit = pd.concat([tr, tu])
    s_fit = np.sign(m.score(fit)[0])
    sur = rule_tree().fit(fit[feat].values, s_fit)

    # published rule tree against the same tree on price-normalised features
    train, test = block(data, upto=CALIB_END), block(data, after=CALIB_END, purge=False)
    y_up = (test["cls3"].values == 0).astype(int)

    def held_out(f):
        t = rule_tree().fit(f(train), train["cls3"].values)
        return t, float(roc_auc_score(y_up, t.predict_proba(f(test))[:, list(t.classes_).index(0)]))

    def normalised(d):
        Z = d[feat].copy()
        cols = [c for c in PRICE_UNITS if c in Z.columns]
        Z[cols] = Z[cols].div(d["close"], axis=0)
        return Z.values

    raw, auc_raw = held_out(lambda d: d[feat].values)
    nrm, auc_nrm = held_out(normalised)
    res = pd.DataFrame([dict(
        n_test=len(te), n_directional=int(takes.sum()), rules_agree_with_signal=round(agree, 3),
        surrogate_rules=int(sur.get_n_leaves()),
        surrogate_fidelity_fit=round(float((sur.predict(fit[feat].values) == s_fit).mean()), 3),
        surrogate_fidelity_test=round(float((sur.predict(te[feat].values) == s_te).mean()), 3),
        rules_published=int(raw.get_n_leaves()), auc_published=round(auc_raw, 3),
        rules_normalised=int(nrm.get_n_leaves()), auc_normalised=round(auc_nrm, 3),
        acc_published=round(float(raw.score(train[feat].values, train["cls3"])), 3),
        acc_normalised=round(float(nrm.score(normalised(train), train["cls3"])), 3))])
    res.to_csv(A / "rule_fidelity.csv", index=False)
    print("\n=== D. RULE LAYER ===")
    print(res.T.to_string(header=False))
    return res


def main():
    data, feat = build_pool(get_engine())
    level_table(data, feat)
    exposure_matched(data, feat)
    deployed_models(data, feat)
    rule_fidelity(data, feat)


if __name__ == "__main__":
    main()
