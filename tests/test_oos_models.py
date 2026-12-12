import numpy as np
import yaml

from scripts.train_oos_models import CONFIG, combinations_for, estimator_for, select_candidate


def test_frozen_matrix_and_candidate_counts():
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    models = config["models"]
    assert sum(len(item["feature_sets"]) for item in models.values()) == 15
    assert {model: len(combinations_for(item["grid"])) for model, item in models.items()} == {
        "OLS": 1, "Ridge": 5, "Lasso": 4, "Huber": 6, "PLS": 5, "RF": 6, "GBRT": 8,
    }
    assert models["RF"]["fixed"]["n_estimators"] == 100
    assert models["PLS"]["fixed"]["scale"] is False
    assert config["random_seed"] == 42


def test_boosting_staged_selection_matches_independent_fits():
    # 以小网格验证前缀复用的数值等价，再在真实数据运行冻结网格。
    config = dict(grid=dict(n_estimators=[5, 8], max_depth=[2], learning_rate=[.1, .2]), fixed=dict(min_samples_leaf=3))
    rng = np.random.default_rng(42)
    x = rng.normal(size=(45, 3))
    y = x[:, 0] - x[:, 1] ** 2
    vx, vy = x[35:], y[35:]
    _, logs = select_candidate("GBRT", config, 42, x[:35], y[:35], vx, vy)
    for row in logs:
        independent = estimator_for("GBRT", config, row["params"], 42).fit(x[:35], y[:35])
        assert row["validation_mse"] == np.mean((vy - independent.predict(vx)) ** 2)
