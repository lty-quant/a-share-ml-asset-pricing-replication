import numpy as np
import pandas as pd
import pytest

from scripts.prepare_temporal_folds import apply_parameters, cross_sectional_ranks, fit_parameters, window_for_year


def test_rank_uses_whole_eligible_month_even_if_y_missing():
    frame = pd.DataFrame({"prediction_month": ["2012-01"] * 4 + ["2012-02"] * 2,
                          "signal": [1., 1., 3., np.nan, 4., np.inf], "label_available": [True, True, False, False, True, True]})
    observed = cross_sectional_ranks(frame, ["signal"]).signal
    np.testing.assert_allclose(observed, [-.5, -.5, 1., np.nan, 0., np.nan], equal_nan=True)


def test_same_day_labels_are_removed_from_training_and_tuning_then_refit_uses_elapsed_labels():
    frame = pd.DataFrame({
        "label_month": ["2008-11", "2008-12", "2009-01", "2011-11", "2011-12", "2012-01", "2012-02"],
        "signal_date": pd.to_datetime(["2008-10-31", "2008-11-28", "2008-12-31", "2011-10-31", "2011-11-30", "2011-12-30", "2012-01-31"]),
        "label_available_date": pd.to_datetime(["2008-11-28", "2008-12-31", "2009-01-23", "2011-11-30", "2011-12-30", "2012-01-31", None]),
        "label_available": [True] * 6 + [False],
    })
    masks, _, _ = window_for_year(frame, 2012)
    assert frame.loc[masks["fit_validation"], "label_month"].tolist() == ["2008-11"]
    assert frame.loc[masks["score_validation"], "label_month"].tolist() == ["2009-01", "2011-11"]
    assert frame.loc[masks["refit_oos"], "label_month"].tolist() == ["2008-11", "2008-12", "2009-01", "2011-11"]
    assert masks["test"].sum() == 2 and masks["score_oos"].sum() == 1


def test_future_data_cannot_change_fitted_transform_or_historical_predictions():
    frame = pd.DataFrame({"prediction_month": ["2008-10"] * 3 + ["2012-01"] * 3,
                          "x": [1., 2., 3., 5., 6., 4.], "y": [.02, .01, .04, 0., 0., 0.]})

    def history(data):
        rank = cross_sectional_ranks(data, ["x"])
        fitting = rank.loc[data.prediction_month.eq("2008-10")]
        fitted = fit_parameters(fitting, ["x"])
        x = apply_parameters(fitting, ["x"], fitted, standardize=True)
        beta = np.linalg.lstsq(x, data.loc[fitting.index, "y"], rcond=None)[0]
        return fitted, x @ beta

    ref, predict = history(frame)
    future = frame.prediction_month.eq("2012-01")
    frame.loc[future, ["x", "y"]] = [[-100., 3.], [300., 8.], [0., 7.]]
    estimate, after = history(frame)
    assert ref == estimate
    np.testing.assert_allclose(predict, after)
    with pytest.raises(ValueError, match="全缺失"):
        fit_parameters(pd.DataFrame({"x": [np.nan]}), ["x"])
