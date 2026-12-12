from pathlib import Path

import numpy as np
import pandas as pd
import scripts.audit_existing_data as audit_data
from scripts.audit_existing_data import read_samples, retained_gaps, rf_date_before
from scripts.review_feature_admission import evidence_status, sample_by_period


def test_rf_excludes_signal_date_weekend_and_sixth_session():
    sessions = pd.bdate_range("2026-05-18", "2026-05-29")
    signal = pd.Timestamp("2026-05-29")
    yields = pd.Series([90, 90, 2.5, 30], index=pd.to_datetime(
        ["2026-05-29", "2026-05-24", "2026-05-22", "2026-05-21"]
    ))
    assert rf_date_before(sessions, signal, yields) == (pd.Timestamp("2026-05-22"), 2.5)
    assert rf_date_before(sessions, signal, yields.drop(pd.Timestamp("2026-05-22"))) == (None, None)


def test_retained_gaps_keep_different_api_coverage(monkeypatch):
    monkeypatch.setattr(audit_data, 'SAMPLES', Path(__file__).parent / 'fixtures' / 'samples')
    def source(*days):
        return pd.DataFrame({"ts_code": "000001.SZ", "trade_date": days})

    gaps = retained_gaps(source("20120110"), source("20120112"), source("20120110", "20120112"))
    assert list(gaps) == [("daily", "20120112"), ("daily_basic", "20120110")]
    assert "close" in read_samples("daily")
    assert "total_mv" not in read_samples("daily")
    assert "total_mv" in read_samples("daily_basic")


def test_conditional_c1_keeps_core_gate_and_reproducible_strata():
    assert evidence_status("F1", [], observed=True) == "CONDITIONAL"
    assert evidence_status("F1", ["future date"], observed=True) == "BLOCKED"
    assert evidence_status("F2_extra", ["domain failed"], observed=True) == "EXCLUDED"
    assert evidence_status("F3_extra", [], observed=False) == "EXCLUDED"
    dates = pd.to_datetime(["2003-01-31", "2012-05-31", "2024-04-30", "2026-07-31"])
    codes = ["600001.SH", "600002.SH", "600003.SH", "000001.SZ", "000002.SZ", "000003.SZ", "800001.BJ"]
    index = pd.MultiIndex.from_product([dates, codes], names=["date", "asset"])
    values = pd.Series(range(len(index)), index=index)
    first = list(sample_by_period(values, np.random.default_rng(42)))
    second = list(sample_by_period(values, np.random.default_rng(42)))
    assert len(first) == 12 and first == second
    assert not any(code.endswith("BJ") or date.year == 2026 for date, code, _ in first)
