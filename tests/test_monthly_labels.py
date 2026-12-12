import pandas as pd
import pytest

from scripts.audit_existing_data import rf_date_before
from scripts.build_monthly_labels import assign_return


def test_label_preserves_forecast_rows_and_separates_halt_delist_and_chain():
    frame = pd.DataFrame({
        "asset": ["A", "B", "C", "D", "E", "F"], "signal_date": pd.Timestamp("2012-01-31"),
        "label_end_date": pd.Timestamp("2012-02-29"), "start_Dnshrtrd": 20, "start_Adjprcwd": 100.,
        "end_Dnshrtrd": [30, None, None, 30, 30, None], "end_Adjprcwd": [105., None, None, 105., 105., None],
        "start_AllDay": [None] * 6, "end_AllDay": [None, "Y", "Y", "N", None, None],
        "start_resume_time": [None] * 6, "end_resume_time": [None, None, None, "10:30", None, None],
        "delist_date": pd.to_datetime([None, None, "2012-02-17", "2012-03-01", None, None]),
        "compound_dretwd": [.05, None, None, .05, .08, None], "rf_return": .002,
    })
    result = assign_return(frame)
    assert result.asset.tolist() == list("ABCDEF")
    assert result.label_available.tolist() == [True, False, False, True, False, False]
    assert result.label_missing_reason.tolist() == ["", "FULL_DAY_VALUATION_UNVERIFIED", "DELISTING_RECOVERY_UNVERIFIED",
                                                    "", "ADJUSTMENT_CHAIN_UNVERIFIED", "MISSING_OR_INVALID_CSMAR_PRICE"]
    assert result.excess_return.iloc[0] == pytest.approx(.048)
    assert result.label_available_date.iloc[0] == pd.Timestamp("2012-02-29")
    assert result.loc[~result.label_available, "total_return"].isna().all()


def test_rf_excludes_signal_day_and_non_sessions():
    sessions = pd.to_datetime(["2024-02-08", "2024-02-19", "2024-02-20", "2024-02-21", "2024-02-22", "2024-02-23", "2024-02-26"])
    yields = pd.Series([1., 2., 3., 4.], index=pd.to_datetime(["2024-02-08", "2024-02-19", "2024-02-25", "2024-02-26"]))
    assert rf_date_before(sessions, pd.Timestamp("2024-02-26"), yields) == (pd.Timestamp("2024-02-19"), 2.)
    assert rf_date_before(sessions, pd.Timestamp("2024-02-26"), yields.drop(pd.Timestamp("2024-02-19"))) == (None, None)
