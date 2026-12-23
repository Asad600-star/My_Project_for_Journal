"""
Tuned tree ensembles and a prospective test of the forecasting models.
======================================================================

A. Earlier hyperparameter work on four of the instruments found that shallower
   trees and larger leaves than those of the system (depth 12, leaf 10) reduce the
   error of ExtraTrees. To make sure that the baseline is not handicapped, depth and
   leaf size are chosen here on the validation block of every walk-forward fold, for
   ExtraTrees on the target and for the correction of H-ECON-ET. Test blocks play no
   part in the choice.
B. Prospective test: the same protocol with one more fold whose test block is the
   period after the sample (2 June to 18 December 2026). Every model is fitted on
   rows up to 1 June 2026, the last 126 labelled rows being the validation block.

Run:
    python -m jobs.volatility_tuning                 # both parts
Outputs: artifacts/volatility_tuned_daily_k5.csv.gz, volatility_tuned_k5.csv, volatility_tuned_dm.csv,
         volatility_tuned_mcs.csv, prospective_forecasts.csv
"""
from __future__ import annotations

import os
from itertools import product

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import roc_auc_score
from sqlalchemy import create_engine

import jobs.econometric_baselines as eb
from jobs.diebold_mariano_test import dm_test
from jobs.econometric_baselines import A, K, SYMBOLS, garch_daily, har_features, prepare, rmse
from jobs.racc_sizing import PROSPECTIVE_END, SAMPLE_END
from jobs.train_baseline import (WF_MIN_TRAIN_ROWS, WF_STEP_DAYS, WF_TEST_DAYS, WF_VAL_DAYS,
                                 build_feature_matrix, compute_targets, get_model_by_name)
from jobs.volatility_models import GRID, SEED, gjr_daily, ols_forecast, qlike, range_features

PARAMS = list(product((6, 9, 12), (10, 20, 50)))          # (max_depth, min_samples_leaf)
N_SELECT, N_FINAL = 200, 500                              # trees while choosing / in the final model


def forest(p, n):
    return ExtraTreesRegressor(n_estimators=n, max_depth=p[0], min_samples_leaf=p[1], random_state=SEED, n_jobs=-1)


def blend(y, b, ml):
    """Weight of the econometric forecast with the lowest validation error."""
    return GRID[int(np.argmin([rmse(y, a * b + (1 - a) * ml) for a in GRID]))]


def one_fold(X, r, H, RG, pos, Y, n_fit, end):
    """Forecasts of all models for one fold; pos holds the train, val and test rows."""
    P = {"GARCH": ols_forecast(garch_daily(r[:n_fit], r[:end], n_fit).reshape(-1, 1), pos, Y["train"]),
         "GJR": ols_forecast(gjr_daily(r[:n_fit], r[:end], n_fit).reshape(-1, 1), pos, Y["train"]),
         "HAR_RG": ols_forecast(RG, pos, Y["train"])}
    P["ECON"] = {s: (P["GARCH"][s] + P["GJR"][s] + P["HAR_RG"][s]) / 3.0 for s in pos}
    b = {s: np.clip(P["ECON"][s], 1e-6, None) for s in pos}
    Xs = {s: X[pos[s]] for s in pos}
    ratio = Y["train"] / b["train"]

    def hybrid(p, n):
        m = forest(p, n).fit(Xs["train"], ratio)
        ml = {s: m.predict(Xs[s]) * b[s] for s in ("val", "test")}
        w = blend(Y["val"], b["val"], ml["val"])
        return {s: w * b[s] + (1 - w) * ml[s] for s in ("val", "test")}

    def plain(p, n):
        m = forest(p, n).fit(Xs["train"], Y["train"])
        return {s: m.predict(Xs[s]) for s in ("val", "test")}

    chosen = {}
    for name, f in (("ET", plain), ("H_ECON", hybrid)):
        P[name] = f((12, 10), N_FINAL)                    # settings of the system
        best = min(PARAMS, key=lambda p: rmse(Y["val"], f(p, N_SELECT)["val"]))
        P[name + "_TUNED"] = f(best, N_FINAL); chosen[name] = best
    return P, chosen


def load(engine, sym):
    df = prepare(engine, sym)
    _, feat = build_feature_matrix(df.copy())
    return df, [c for c in feat if c in df.columns]


MODELS = ["GARCH", "ECON", "ET", "ET_TUNED", "H_ECON", "H_ECON_TUNED"]


def walk_forward(engine):
    frames, picks = [], []
    for sym in SYMBOLS:
        df, feat = load(engine, sym)
        X, r, H, RG = df[feat].values, df["log_return"].values, har_features(df), range_features(df)
        i, fold = WF_MIN_TRAIN_ROWS, 0
        while i <= len(df) - (WF_VAL_DAYS + WF_TEST_DAYS):
            j, e = i + WF_VAL_DAYS, i + WF_VAL_DAYS + WF_TEST_DAYS
            tr, va, te = (compute_targets(df.iloc[a:b].copy(), K) for a, b in ((0, i), (i, j), (j, e)))
            pos = {"train": np.arange(len(tr)), "val": np.arange(i, i + len(va)), "test": np.arange(j, j + len(te))}
            Y = {"train": tr["target_vol_kd"].values, "val": va["target_vol_kd"].values, "test": te["target_vol_kd"].values}
            P, ch = one_fold(X, r, H, RG, pos, Y, i, e)
            frames.append(pd.DataFrame({"symbol": sym, "fold": fold, "date": df["date"].values[pos["test"]], "y": Y["test"],
                                        **{m: P[m]["test"] for m in MODELS}}))
            picks += [(k, *v) for k, v in ch.items()]
            i += WF_STEP_DAYS; fold += 1
        print(f"{sym}: {fold} folds", flush=True)
    d = pd.concat(frames, ignore_index=True)
    d.to_csv(A / "volatility_tuned_daily_k5.csv.gz", index=False, compression="gzip")
    print("\nchosen (depth, leaf):")
    print(pd.DataFrame(picks, columns=["model", "depth", "leaf"]).value_counts().to_string())


def evaluate():
    """RMSE and QLIKE as in volatility_models, daily Diebold-Mariano tests, and the model
    confidence set of the published models with the tuned ExtraTrees added."""
    d = pd.read_csv(A / "volatility_tuned_daily_k5.csv.gz")
    res = pd.DataFrame([dict(symbol=sym, model=m,
                             rmse=np.mean([rmse(f["y"], f[m]) for _, f in g.groupby("fold")]),
                             qlike=float(qlike(g["y"], g[m]).mean()))
                        for sym, g in d.groupby("symbol") for m in MODELS])
    res.to_csv(A / "volatility_tuned_k5.csv", index=False)
    print("\n=== A. MEAN OVER THE EIGHT INSTRUMENTS ===")
    print(res.groupby("model")[["rmse", "qlike"]].mean().loc[MODELS].round(5).to_string())
    print(res.pivot(index="symbol", columns="model", values="rmse")[MODELS].round(5).to_string())

    # each date keeps the forecast of the latest fold, as in volatility_models
    def latest(x):
        return x.sort_values(["symbol", "date", "fold"]).drop_duplicates(["symbol", "date"], keep="last")

    u = latest(d)
    losses = (("squared error", lambda y, p: (y - p) ** 2), ("QLIKE", qlike))
    dm = []
    for loss, f in losses:
        for a, b in (("H_ECON", "ET_TUNED"), ("H_ECON", "H_ECON_TUNED"), ("H_ECON_TUNED", "ECON"),
                     ("ET_TUNED", "GARCH"), ("ET_TUNED", "ET")):
            for sym, g in u.groupby("symbol"):
                la, lb = np.asarray(f(g["y"], g[a])), np.asarray(f(g["y"], g[b]))
                dm.append(dict(loss=loss, model_a=a, model_b=b, symbol=sym, T=len(g),
                               p_a_better=dm_test(la, lb, horizon=K, alternative="less")["p_value"],
                               p_b_better=dm_test(la, lb, horizon=K, alternative="greater")["p_value"]))
    dm = pd.DataFrame(dm)
    dm.to_csv(A / "volatility_tuned_dm.csv", index=False)
    g = dm.groupby(["loss", "model_a", "model_b"])[["p_a_better", "p_b_better"]].agg(lambda p: int((p < 0.05).sum()))
    print("\nnumber of instruments with a significantly lower loss (A better, B better):")
    print(g.to_string())

    from arch.bootstrap import MCS
    from jobs.volatility_models import MODELS as PUBLISHED, OUT
    pub = pd.read_csv(OUT)
    t = latest(pub[pub["split"] == "test"]).merge(u[["symbol", "date", "ET_TUNED"]], on=["symbol", "date"], validate="one_to_one")
    rows = []
    for loss, f in losses:
        for sym, g in t.groupby("symbol"):
            L = pd.DataFrame({m: f(g["y"].values, g[m].values) for m in PUBLISHED + ["ET_TUNED"]})
            mcs = MCS(L, size=0.10, reps=2000, block_size=10, bootstrap="stationary", seed=SEED)
            mcs.compute()
            rows += [dict(loss=loss, symbol=sym, model=m, in_mcs=m in set(mcs.included)) for m in L.columns]
    r = pd.DataFrame(rows)
    r.to_csv(A / "volatility_tuned_mcs.csv", index=False)
    print("\ninstruments for which a model is in the 90% MCS (tuned ExtraTrees added):")
    print(r.groupby(["model", "loss"]).in_mcs.sum().unstack().to_string())


def prospective(engine):
    rows = []
    for sym in SYMBOLS:
        df, feat = load(engine, sym)
        X, r, H, RG = df[feat].values, df["log_return"].values, har_features(df), range_features(df)
        cut = int((df["date"] <= pd.to_datetime(SAMPLE_END)).sum())        # rows known on the last day of the sample
        i = cut - WF_VAL_DAYS
        tr, va, te = (compute_targets(df.iloc[a:b].copy(), K) for a, b in ((0, i), (i, cut), (cut, len(df))))
        pos = {"train": np.arange(len(tr)), "val": np.arange(i, i + len(va)), "test": np.arange(cut, cut + len(te))}
        Y = {"train": tr["target_vol_kd"].values, "val": va["target_vol_kd"].values, "test": te["target_vol_kd"].values}
        P, _ = one_fold(X, r, H, RG, pos, Y, i, len(df))
        for m in MODELS:
            rows.append(dict(task="volatility", symbol=sym, model=m, n=len(te), rmse=rmse(Y["test"], P[m]["test"]),
                             qlike=float(qlike(Y["test"], P[m]["test"]).mean())))
        for m in ("LOGREG", "HYBRID_VOTING", "RF"):
            clf, _ = get_model_by_name("direction", m)
            p = clf.fit(X[pos["train"]], tr["target_direction"].values).predict_proba(X[pos["test"]])[:, 1]
            rows.append(dict(task="direction", symbol=sym, model=m, n=len(te),
                             auc=float(roc_auc_score(te["target_direction"].values, p))))
    res = pd.DataFrame(rows)
    res.to_csv(A / "prospective_forecasts.csv", index=False)
    print(f"\n=== B. PROSPECTIVE TEST, {SAMPLE_END} to {PROSPECTIVE_END} ===")
    v = res[res.task == "volatility"]
    print(v.groupby("model")[["rmse", "qlike"]].mean().loc[MODELS].round(5).to_string())
    print(v.pivot(index="symbol", columns="model", values="rmse")[MODELS].round(5).to_string())
    print(res[res.task == "direction"].pivot(index="symbol", columns="model", values="auc").round(3).to_string())
    print(res[res.task == "direction"].groupby("model").auc.mean().round(3).to_string())


def main():
    engine = create_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
    eb.END = PROSPECTIVE_END
    prospective(engine)
    eb.END = SAMPLE_END
    walk_forward(engine)
    evaluate()


if __name__ == "__main__":
    main()
