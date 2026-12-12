import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_monthly_portfolios import add_nav_and_metrics, apply_costs, benchmark_rows, deciles, holdings


def test_sort_and_ties_precede_future_label_and_market_cap():
    data = pd.DataFrame({"asset": list("LKJIHGFEDCBA"), "y_pred": np.ones(12),
                         "total_return": [0.] * 11 + [np.nan], "market_cap": [10.] * 11 + [np.nan]})
    rank = deciles(data)
    assert rank.asset.tolist() == list("ABCDEFGHIJKL")
    assert rank.decile.tolist() == [1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert len(rank) == 12


def test_drift_turnover_and_cost_exact_values():
    df = pd.DataFrame(dict(asset=["A", "B"], market_cap=[1., 1.], total_return=[.2, 0.]))
    target, drift, first = holdings(df, "VW", .003, pd.Series(dtype=float))
    assert target.tolist() == [.5, .5]
    assert first["gross_return"] == pytest.approx(.10)
    assert first["buy"] == pytest.approx(1.) and first["sell"] == 0.
    assert drift.tolist() == pytest.approx([.6/1.1, .5/1.1])
    target, _, second = holdings(df, "EW", .003, drift)
    assert second["buy"] == pytest.approx(.5 - .5/1.1)
    assert second["sell"] == pytest.approx(.6/1.1 - .5)
    data = pd.DataFrame([dict(second, turnover_two_way=second["buy"] + second["sell"])])
    cost = apply_costs(data).set_index("cost_bps")
    assert cost.loc[40, "net_return"] == pytest.approx((1 - .002 * (second["buy"] + second["sell"])) * 1.1 - 1)
    assert cost.loc[0, "net_return"] == pytest.approx(.1)


def test_missing_return_no_reweight_and_cash_earns_retained_rf():
    df = pd.DataFrame(dict(asset=["A", "B"], market_cap=pd.array([1., 3.], dtype="Float64"),
                           total_return=pd.array([.2, np.nan], dtype="Float64")))
    target, drift, status = holdings(df, "VW", .003, pd.Series(dtype=float))
    assert target.tolist() == [.25, .75] and drift is None
    assert status["missing_label_weight"] == .75 and np.isnan(status["gross_return"])
    _, _, blank = holdings(df.head(0), "VW", .003, pd.Series(dtype=float))
    assert blank["cash_weight"] == 1. and blank["gross_return"] == .003
    df.loc[0, "market_cap"] = np.nan
    result, _, status = holdings(df, "VW", .003, pd.Series(dtype=float))
    assert status["target_status"] == "MARKET_CAP_UNAVAILABLE" and result.isna().all()


def test_nav_preserves_gap_and_restarts_only_segment_display():
    data = pd.DataFrame(dict(model_id="OLS", feature_set="F1", portfolio="D10", weight_method="VW", cost_bps=0,
                             label_month=["2012-01", "2012-02", "2012-03"], net_return=[.1, np.nan, .2],
                             gross_return=[.1, np.nan, .2], rf_return=.001, turnover_two_way=.5))
    result, metrics = add_nav_and_metrics(data)
    np.testing.assert_allclose(result.nav_within_segment, [1.1, np.nan, 1.2], equal_nan=True)
    assert metrics.scope.tolist() == ["full_window", "valid_segment", "valid_segment"]
    assert np.isnan(metrics.loc[0, "annualized"])


def test_price_index_is_separate_and_requires_exact_endpoints():
    anchors = pd.DataFrame({"signal_date": pd.to_datetime(["2012-01-31", "2012-02-29"]),
                            "label_end_date": pd.to_datetime(["2012-02-29", "2012-03-30"])})
    values = pd.DataFrame({"trade_date": pd.to_datetime(["2012-01-31", "2012-02-29", "2012-03-29"]), "close": [100, 110, 115]})
    result = benchmark_rows(anchors, values, "price")
    assert result.portfolio.eq("CSI300_PRICE").all()
    assert result.gross_return.iloc[0] == pytest.approx(.1)
    assert pd.isna(result.gross_return.iloc[1])
