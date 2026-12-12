import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_hac

from scripts.evaluate_oos_models import RUNS, hac_mean, hypothesis_table, pooled
from scripts import evaluate_oos_models


def test_oos_r2_uses_zero_forecast_benchmark_and_pooled_losses():
    y, prediction = np.array([.2, .2, -.1]), np.array([.1, .2, .1])
    result = pooled(y, prediction)
    assert result["r2_oos"] == pytest.approx(1 - .05 / .09)
    assert result["mse"] == pytest.approx(.05 / 3)


def test_hac_and_holm_family_match_prespecified_protocol():
    x = np.array([1., 2., 3., 4., .5, -1., 3., 9.])
    model = sm.OLS(x, np.ones((len(x), 1))).fit()
    assert hac_mean(x)["se"] == pytest.approx(np.sqrt(cov_hac(model, nlags=6)[0, 0]))
    assert hac_mean(x[:4])["lag"] == 3
    losses = pd.DataFrame({pair: x * (1 + i / 10) for i, pair in enumerate(RUNS)})
    hypotheses = hypothesis_table(losses)
    assert hypotheses.hypothesis.value_counts().to_dict() == {"H1": 12, "H2": 7}
    assert hypotheses.p_holm.ge(hypotheses.p_value).all()


def test_synthetic_evaluation_creates_full_output_shape(tmp_path, monkeypatch):
    # 合成小截面覆盖所有预设月份，隔离正式预测、状态和报告。
    monkeypatch.setattr(evaluate_oos_models, "ROOT", tmp_path)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    output = tmp_path / "outputs"
    for directory in ["panel", "predictions"]:
        (output / directory).mkdir(parents=True)
    realized = pd.period_range("2012-01", "2026-06", freq="M")
    truth = pd.DataFrame({"asset": ["A", "B", "C"] * len(realized), "label_month": realized.repeat(3).astype(str),
                          "prediction_month": (realized.repeat(3) - 1).astype(str),
                          "label_end_date": realized.repeat(3).to_timestamp(how="end").normalize(),
                          "signal_date": (realized.repeat(3) - 1).to_timestamp(how="end").normalize(),
                          "label_available": [True, True, False] * len(realized), "source_version": "synthetic",
                          "excess_return": np.tile([-.1, .2, np.nan], len(realized))})
    truth.to_parquet(output / "panel/model_panel.parquet", index=False)
    base = truth.rename(columns={"source_version": "data_version", "excess_return": "y_true"})
    data = pd.concat([base.assign(model_id=model, feature_set=features,
                                  y_pred=np.tile([-.09, .19, 0.], len(realized)) * (1 + i / 40))
                      for i, (model, features) in enumerate(RUNS)], ignore_index=True)
    data.to_parquet(output / "predictions/oos_predictions.parquet", index=False)
    result = evaluate_oos_models.run()
    assert (result["models"], result["months"], result["comparisons"]) == (15, 174, 19)
    assert (output / "evaluation/figures/oos_r2.png").stat().st_size > 0
    assert len(pd.read_csv(output / "evaluation/model_metrics.csv")) == 45
