"""Conformal risk control, the Diebold-Mariano test and the deflated Sharpe ratio."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from jobs.diebold_mariano_test import dm_test
from jobs.racc import B, crc_threshold


def _draw(rng, n):
    s = rng.random(n)
    # the loss is larger when the score is small, as for a useful abstention score
    loss = np.clip(rng.exponential(1.0 - 0.8 * s), 0, B)
    return s, loss


def test_crc_threshold_is_smallest_feasible():
    rng = np.random.default_rng(1)
    s, loss = _draw(rng, 2000)
    grid = np.quantile(s, np.linspace(0, 1, 101))
    for alpha in (0.1, 0.3, 0.5):
        t = crc_threshold(s, loss, alpha, grid)
        n = len(loss)
        bound = lambda u: (n * np.mean(loss * (s >= u)) + B) / (n + 1)
        assert bound(t) <= alpha
        earlier = grid[grid < t]
        assert all(bound(u) > alpha for u in earlier)


def test_crc_threshold_abstains_when_no_threshold_is_feasible():
    s = np.linspace(0.0, 0.5, 50)
    loss = np.full(50, B)
    assert crc_threshold(s, loss, 0.01, np.quantile(s, np.linspace(0, 1, 101))) == np.inf


def test_crc_threshold_matches_a_direct_search_with_ties():
    """The vectorised threshold equals a direct search over the fixed grid,
    also for a step-function score with many ties (as after PAV calibration)."""
    from jobs.racc import GRID
    rng = np.random.default_rng(4)
    s = np.round(rng.uniform(0, 0.5, 900), 2)
    loss = np.clip(rng.exponential(0.6, 900), 0, B)
    n = len(loss)
    for alpha in (0.02, 0.1, 0.25, 0.4):
        direct = next((u for u in GRID if (np.sum(loss * (s >= u)) + B) / (n + 1) <= alpha), np.inf)
        assert crc_threshold(s, loss, alpha) == direct


def test_crc_controls_expected_risk_under_exchangeability():
    """Proposition 1: E[L_test] <= alpha when calibration and test are i.i.d."""
    rng = np.random.default_rng(2)
    alpha, risks = 0.3, []
    for _ in range(300):
        s_ca, l_ca = _draw(rng, 300)
        s_te, l_te = _draw(rng, 300)
        t = crc_threshold(s_ca, l_ca, alpha, np.quantile(s_ca, np.linspace(0, 1, 101)))
        risks.append(np.mean(l_te * (s_te >= t)))
    assert np.mean(risks) <= alpha


def test_dm_test_detects_a_clear_difference_and_is_antisymmetric():
    rng = np.random.default_rng(3)
    a = rng.normal(1.0, 0.1, 40)
    b = a + 0.2 + rng.normal(0, 0.05, 40)
    ab, ba = dm_test(a, b), dm_test(b, a)
    assert ab["p_value"] < 0.01
    assert ab["DM"] == pytest.approx(-ba["DM"])
    assert ab["p_value"] == pytest.approx(ba["p_value"])


def test_deflated_sharpe_penalises_many_trials(tmp_path, monkeypatch):
    import jobs.robustness_checks as rc
    monkeypatch.setattr(rc, "A", tmp_path)
    rng = np.random.default_rng(4)
    few = {f"s{i}": rng.normal(0.0005, 0.01, 600) for i in range(2)}
    many = dict(few, **{f"x{i}": rng.normal(0.0, 0.01, 600) for i in range(30)})
    d_few, d_many = rc.deflated_sharpe(few).iloc[0], rc.deflated_sharpe(many).iloc[0]
    # more trials raise the Sharpe ratio expected from luck alone
    assert d_many["expected_max_sharpe_null_ann"] > d_few["expected_max_sharpe_null_ann"]
    assert 0.0 <= d_many["deflated_sharpe_prob"] <= 1.0
    assert (tmp_path / "robustness_dsr.csv").exists()


def test_online_threshold_bound_holds_for_an_adversarial_sequence():
    """Proposition 2: the average daily risk stays below alpha + ((M - t0)/gamma + 2 lag B)/T
    even when the losses switch abruptly between regimes (no exchangeability)."""
    from jobs.racc import online_thresholds
    rng = np.random.default_rng(5)
    T, per_day, gamma, lag, alpha, t0 = 400, 8, 0.05, 6, 0.3, 0.05
    day = np.repeat(np.arange(T), per_day)
    s = rng.random(T * per_day) * 0.5
    crisis = (day // 50) % 2 == 1                    # alternating calm and crisis blocks
    loss = np.where(crisis, np.clip(rng.exponential(2.0, T * per_day), 0, B),
                    np.clip(rng.exponential(0.2, T * per_day), 0, B))
    act, thr = online_thresholds(day, s, loss, alpha, t0, gamma, lag)
    daily = np.array([np.mean(loss[day == j] * act[day == j]) for j in range(T)])
    assert daily.mean() <= alpha + ((0.5 - t0) / gamma + 2 * lag * B) / T
    assert abs(daily.mean() - alpha) < 0.05          # it also tracks alpha closely
    assert thr.max() <= 0.5 + gamma * lag * B        # the threshold stays bounded


def test_online_threshold_uses_only_resolved_labels():
    from jobs.racc import online_thresholds
    rng = np.random.default_rng(6)
    day = np.repeat(np.arange(60), 4)
    s, loss = rng.random(240) * 0.5, rng.random(240)
    _, thr_a = online_thresholds(day, s, loss, 0.2, 0.1, 0.05, 6)
    loss_b = loss.copy()
    loss_b[day >= 40] = 3.0                          # change losses from day 40 onwards
    _, thr_b = online_thresholds(day, s, loss_b, 0.2, 0.1, 0.05, 6)
    assert np.allclose(thr_a[:46], thr_b[:46])        # thresholds up to day 45 are unaffected
    assert not np.allclose(thr_a[46:], thr_b[46:])


def test_qlike_is_zero_only_for_a_perfect_forecast_and_penalises_under_prediction():
    from jobs.volatility_models import qlike
    y = np.array([0.01, 0.02, 0.015])
    assert np.allclose(qlike(y, y), 0.0)
    # QLIKE is asymmetric: under-predicting the variance costs more than over-predicting it
    assert qlike(y, 0.8 * y).mean() > qlike(y, 1.2 * y).mean() > 0


def test_racc_score_does_not_use_the_calibration_labels():
    """Proposition 1 needs a score fixed before the calibration data are seen:
    changing the labels of the calibration block must not change its scores."""
    from jobs.racc import fit_racc
    rng = np.random.default_rng(7)

    def frame(n):
        X = rng.standard_normal((n, 4))
        r = 0.01 * X[:, 0] + 0.02 * rng.standard_normal(n)
        return pd.DataFrame({"f0": X[:, 0], "f1": X[:, 1], "f2": X[:, 2], "f3": X[:, 3],
                             "target_direction": (r >= 0).astype(int), "target_return_kd": r,
                             "target_vol_kd": 0.01 + 0.002 * np.abs(X[:, 1]),
                             "cls3": np.where(r > 0.01, 0, np.where(r < -0.01, 2, 1))})
    tr, tu, ca = frame(1500), frame(400), frame(400)
    feat = ["f0", "f1", "f2", "f3"]
    m = fit_racc(tr, tu, feat)
    s1, _, _ = m.score(ca)
    ca2 = ca.copy()
    ca2["target_direction"] = 1 - ca2["target_direction"]          # flip the calibration labels
    m2 = fit_racc(tr, tu, feat)
    s2, _, _ = m2.score(ca2)
    assert np.allclose(s1, s2) and m.lam == m2.lam


def test_block_bootstrap_is_wider_for_dependent_folds(monkeypatch):
    """Consecutive test blocks overlap by half; resampling blocks of folds must keep
    that dependence and therefore give wider intervals than resampling single folds."""
    import jobs.make_paper_figures as m
    x = np.repeat(np.random.default_rng(0).normal(size=30), 2)        # pairs of equal neighbours
    lo2, hi2 = m.boot_ci(x, np.random.default_rng(1))
    monkeypatch.setattr(m, "BLOCK", 1)
    lo1, hi1 = m.boot_ci(x, np.random.default_rng(1))
    assert lo2 < x.mean() < hi2
    assert hi2 - lo2 > 1.1 * (hi1 - lo1)


def test_exposure_control_scales_the_portfolio_return():
    """The exposure-matched control multiplies every position, hence return and cost, by a constant."""
    from jobs.racc_controls import portfolio
    rng = np.random.default_rng(0)
    pos, fwd = np.sign(rng.normal(size=(50, 8))), rng.normal(scale=0.01, size=(50, 8))
    np.testing.assert_allclose(portfolio(0.33 * pos, fwd), 0.33 * portfolio(pos, fwd))


def test_crc_size_is_the_largest_feasible_size():
    from jobs.racc_sizing import W_GRID, crc_size
    loss = np.random.default_rng(0).uniform(0, B, size=400)
    for alpha in (0.05, 0.3, 0.8):
        w = crc_size(loss, alpha)
        assert (w * loss.sum() + B) / (len(loss) + 1) <= alpha
        assert w == 1.0 or ((w + 0.001) * loss.sum() + B) / (len(loss) + 1) > alpha
    assert crc_size(loss[:3], 0.05) == 0.0            # too few points: no position
    assert W_GRID[0] == 0.0 and W_GRID[-1] == 1.0


def test_online_size_bound_holds_for_any_sequence_and_uses_resolved_losses_only():
    """Corollary of Proposition 2: mean risk <= alpha + (w1 / gamma + 2 d B) / T."""
    from jobs.racc_sizing import online_sizes
    rng, gamma, lag = np.random.default_rng(1), 0.05, 6
    for T in (5, 60, 400):
        for seq in (np.full(T, B), rng.uniform(0, B, T), np.where(np.arange(T) % 40 < 20, B, 0.0)):
            for w1 in (0.0, 0.4, 1.0):
                w = online_sizes(seq, 0.3, w1, gamma, lag)
                assert ((0 <= w) & (w <= 1)).all()
                assert np.mean(w * seq) <= 0.3 + (w1 / gamma + 2 * lag * B) / T + 1e-12
    a = rng.uniform(0, B, 50); b = a.copy(); b[30:] = 0.0      # change the future
    np.testing.assert_array_equal(online_sizes(a, 0.3, 0.5, gamma, lag)[:30 + lag], online_sizes(b, 0.3, 0.5, gamma, lag)[:30 + lag])


def test_execution_returns_use_only_prices_after_the_decision():
    from jobs.racc_execution import execution_returns
    d = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=4), "symbol": "A",
                      "open": [10.0, 20.0, 30.0, 45.0], "close": [11.0, 22.0, 33.0, 66.0]})
    r = execution_returns(d)
    assert r["close"].tolist() == pytest.approx([1.0, 0.5, 1.0, 0.0])
    assert r["next open"].tolist() == pytest.approx([0.5, 0.5, 0.0, 0.0])     # bought at the open of day t+1
    assert r["next close"].tolist() == pytest.approx([0.5, 1.0, 0.0, 0.0])
    changed = d.assign(open=[99.0, 20.0, 30.0, 45.0], close=[77.0, 22.0, 33.0, 66.0])
    later = ["next open", "next close"]                                       # prices of the decision day play no part
    assert execution_returns(changed)[later].equals(r[later])


def test_overlapping_positions_hold_every_decision_for_the_full_period():
    from jobs.racc_execution import overlapping
    pos = np.zeros((8, 1)); pos[2] = 1.0
    out = overlapping(pos, 5)[:, 0]
    assert out.tolist() == pytest.approx([0, 0, 0.2, 0.2, 0.2, 0.2, 0.2, 0])
    assert np.array_equal(overlapping(pos, 1), pos)


def test_importing_the_daily_update_runs_nothing(monkeypatch):
    """The daily job downloads prices and writes to the database; importing it must not start it."""
    import importlib, subprocess, sys
    def refuse(*args, **kwargs):
        raise AssertionError("a subprocess was started on import")
    monkeypatch.setattr(subprocess, "run", refuse)
    sys.modules.pop("jobs.daily_update", None)
    module = importlib.import_module("jobs.daily_update")
    assert callable(module.main)


def test_shap_file_matches_the_horizon_of_the_forecast(tmp_path, monkeypatch):
    import services.predict as sp
    monkeypatch.setattr(sp, "ARTIFACTS_DIR", tmp_path)
    assert sp.shap_file_for("AAPL", 5) is None
    (tmp_path / "shap_AAPL_direction.json").write_text("{}")             # old name, 5-day model
    assert sp.shap_file_for("AAPL", 5).name == "shap_AAPL_direction.json"
    assert sp.shap_file_for("AAPL", 20) is None                          # never the 5-day file for k = 20
    (tmp_path / "shap_AAPL_direction_k20.json").write_text("{}")
    assert sp.shap_file_for("AAPL", 20).name == "shap_AAPL_direction_k20.json"
    (tmp_path / "shap_AAPL_direction_k5.json").write_text("{}")
    assert sp.shap_file_for("AAPL", 5).name == "shap_AAPL_direction_k5.json"


def test_var_coverage_of_the_centred_volatility_target():
    """With the true volatility the exceedance rate is nominal; the k-divisor standard
    deviation of k returns holds (k-1)/k of the variance, which sqrt(k/(k-1)) restores."""
    from jobs.var_coverage import K, exceedance
    rng = np.random.default_rng(0)
    r = rng.normal(scale=0.01, size=(200_000, K))
    ret = r.sum(axis=1)
    assert abs(exceedance(ret, np.full(len(r), 0.01), 1.645) - 0.05) < 0.002
    centred = np.sqrt((r.std(axis=1, ddof=0) ** 2).mean())          # what an unbiased forecast of Eq. 8 squared holds
    np.testing.assert_allclose(centred ** 2, 0.01 ** 2 * (K - 1) / K, rtol=0.01)
    assert exceedance(ret, np.full(len(r), centred), 1.645) > 0.06
    assert abs(exceedance(ret, np.full(len(r), centred), 1.645, corrected=True) - 0.05) < 0.002


def test_published_rules_partition_the_feature_space():
    """The 66 published rules never overlap: every pair is separated by at least one feature."""
    import json
    from pathlib import Path
    kb = json.loads((Path(__file__).resolve().parents[1] / "production_rules_knowledge_base.json").read_text())
    box = [{f: (-np.inf if lo is None else lo, np.inf if hi is None else hi) for f, (lo, hi) in r["bounds"].items()}
           for r in kb["rules"]]
    assert len(box) == kb["total_rules"] == 66 and sum(r["support"] for r in kb["rules"]) == 17440
    assert min(r["support"] for r in kb["rules"]) >= kb["tree_min_samples_leaf"]
    for i, a in enumerate(box):
        for b in box[i + 1:]:
            assert any(max(a[f][0], b[f][0]) >= min(a[f][1], b[f][1]) for f in set(a) & set(b))
    # every random point fires exactly one rule
    feats = sorted({f for b in box for f in b})
    cuts = {f: sorted({x for b in box if f in b for x in b[f] if np.isfinite(x)}) for f in feats}
    rng = np.random.default_rng(0)
    pts = {f: rng.choice([c[0] - 1, *c, c[-1] + 1], 20_000) for f, c in cuts.items()}
    fired = sum(np.logical_and.reduce([(pts[f] > lo) & (pts[f] <= hi) for f, (lo, hi) in b.items()]).astype(int) for b in box)
    assert (fired == 1).all()
