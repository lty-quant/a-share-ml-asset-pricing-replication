import pandas as pd

from scripts.audit_csmar_history import KEY, integer_codes
from scripts.reconcile_csmar_history import NEW, OLD, compare_exports, reconcile
from scripts.reconstruct_csmar_month_ends import ST, STATUS_NAMES, classify, evaluate, month_roster


def test_export_comparison_does_not_hide_conflict_or_use_old_only():
    rows = [["000001", "2012-01-04", "4", "1", NEW], ["000001", "2012-01-04", "4", "2", OLD],
            ["000001", "2012-01-05", "4", None, NEW], ["000001", "2012-01-05", "4", None, OLD],
            ["000002", "2012-01-05", "4", "1", OLD]]
    fields = [*KEY, "Trdsta"]
    frame = pd.DataFrame(rows, columns=[*fields, "source_file"], dtype="string[pyarrow]")
    totals, differences, _, _ = compare_exports(frame, fields, "2012")
    assert (totals["matched_exact"], totals["mismatched"], totals["old_only"]) == (1, 1, 1)
    assert differences[-1]["mismatched"] == 1
    clean, conflicts, duplicates, conflict_keys = reconcile(frame, KEY, fields)
    assert (len(clean), len(conflicts), duplicates, conflict_keys) == (1, 2, 4, 1)
    assert clean.iloc[0].source_file == NEW


def test_status_types_at_cutoff_and_ambiguous_suspension():
    assert [STATUS_NAMES[str(i)] in ST for i in range(1, 17)] == [
        False, True, True, False, True, True, False, True, True, False, True, True, False, True, True, False]
    assert integer_codes(pd.Series(["4.0", "16", "1.50"], dtype="string[pyarrow]")).tolist() == ["4", "16", "1.50"]
    rows = [["2", "50", None, None], [None, None, "Y", "Y"], [None, None, None, None],
            ["4", "10", None, None], ["16", "8", None, None], ["1", "2", "N", "N"],
            ["1", "2", "Y", "N"], ["1", "2", "N", "Y"]]
    frame = pd.DataFrame(rows, columns=["Trdsta", "Dnshrtrd", "AllDay", "susp_st"], dtype="string[pyarrow]")
    frame = frame.assign(susp_source_file=frame.AllDay, known_listing=True, age_gt_one_year=True,
                         daily_key_conflict=False, susp_key_conflict=False, Trddt="2002-06-28", resume_time=None)
    result = classify(frame)
    assert result.eligible.tolist() == [False, False, False, True, False, False, False, False]
    assert result.known_joint.tolist() == [True, True, False, True, True, False, False, False]
    assert result.loc[1, "suspension_state"] == "FULL_DAY"
    assert result.loc[4, "pt_flag"]
    assert result.loc[5, "suspension_state"] == "PARTIAL_TRADED_CLOSE_UNKNOWN"
    assert result.loc[6, "suspension_state"] == "CONFLICT"
    assert result.loc[7, "st_conflict"]
    frame.loc[5, "resume_time"] = "10:30"
    assert classify(frame).loc[5, "suspension_state"] == "PARTIAL_RESUMED_BEFORE_CLOSE"


def test_list_anniversary_delist_and_continuous_frozen_windows():
    date = pd.Timestamp("2002-06-28")
    rows = pd.DataFrame({"list_date": pd.to_datetime(["2001-06-28", "2001-06-27", "2001-06-27"]),
                         "delist_date": pd.to_datetime([None, None, "2002-06-28"])})
    rows["anniversary"] = rows.list_date + pd.DateOffset(years=1)
    assert month_roster(rows, date).age_gt_one_year.tolist() == [False, True]
    months = pd.period_range("2002-01", "2012-11", freq="M")
    coverage = pd.DataFrame({"prediction_month": months.astype(str),
                             "next_month_end": (months + 1).astype(str) + "-28",
                             "gate_pass": months > pd.Period("2003-11", "M")})
    assert evaluate(coverage)["viable_segments"][0]["train_months"] == 60
    coverage.loc[coverage.prediction_month.eq("2003-12"), "gate_pass"] = False
    assert evaluate(coverage)["viable_segments"] == []
    coverage.gate_pass = months > pd.Period("2003-11", "M")
    coverage.loc[coverage.prediction_month.eq("2012-10"), "gate_pass"] = False
    assert evaluate(coverage)["viable_segments"] == []
