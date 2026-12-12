"""Task 09：由冻结 OOS 文件计算共同样本指标与 19 项 HAC/Holm 比较。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

from .audit_existing_data import ROOT, fingerprint
from .reconcile_csmar_history import write_csv


KEY = ["asset", "label_month", "prediction_month"]
BASE_MODELS = ["OLS", "Ridge", "Lasso", "Huber", "PLS", "RF", "GBRT"]
RUNS = [(m, feature) for m in BASE_MODELS for feature in (["F1", "F2", "F3"] if m == "OLS" else ["F2", "F3"])]


def hac_mean(diff, max_lag=6):
    # 常数项回归的 HAC 方差。Bartlett 权重，样本修正 T / (T-1)。
    x = np.asarray(diff, dtype=float)
    n = len(x)
    if n < 2 or not np.isfinite(x).all():
        return dict(mean=np.nan, se=np.nan, statistic=np.nan, p_value=np.nan, lag=0, months=n)
    mean = x.mean()
    residual = x - mean
    lag = min(max_lag, n - 1)
    covariance = float(residual @ residual)
    for k in range(1, lag + 1):
        covariance += 2 * (1 - k / (lag + 1)) * float(residual[k:] @ residual[:-k])
    se = np.sqrt(max(covariance, 0.) / (n * (n - 1)))
    statistic = mean / se if se else (np.copysign(np.inf, mean) if mean else 0.)
    return dict(mean=mean, se=se, statistic=statistic, p_value=2 * norm.sf(abs(statistic)), lag=lag, months=n)


def hypothesis_table(losses):
    pairs = [("H1", ("OLS", f), (model, f)) for f in ("F2", "F3") for model in BASE_MODELS[1:]]
    pairs += [("H2", (model, "F2"), (model, "F3")) for model in BASE_MODELS]
    rows = []
    for hypothesis, baseline, candidate in pairs:
        spread = losses[baseline] - losses[candidate]
        rows.append(dict(hypothesis=hypothesis, baseline="_".join(baseline), candidate="_".join(candidate),
                         **hac_mean(spread)))
    table = pd.DataFrame(rows)
    if len(table) != 19 or not table.p_value.notna().all():
        raise ValueError("正式 19 项比较没有完整共同月度输入")
    reject, adjusted, _, _ = multipletests(table.p_value, alpha=.05, method="holm")
    return table.assign(p_holm=adjusted, reject_holm_5pct=reject)


def pooled(y, pred):
    err = np.asarray(y) - np.asarray(pred)
    sse = float(err @ err)
    diff = np.asarray(y)
    denom = float(diff @ diff)
    return dict(n=len(err), sse=sse, zero_baseline_sse=denom, r2_oos=1 - sse / denom if denom else np.nan,
                mse=sse / len(err) if len(err) else np.nan, mae=np.abs(err).mean() if len(err) else np.nan)


def validate_predictions(path):
    model = ROOT / "outputs/panel/model_panel.parquet"
    truth = pd.read_parquet(model, columns=[*KEY, "label_available", "excess_return", "signal_date", "label_end_date", "source_version"])
    truth = truth.loc[truth.label_month.ge("2012-01")].sort_values(KEY).set_index(KEY)
    # 校验所有实验在同一个已冻结的完整预测池，标签与 Task 06 完全一致。
    columns = [*KEY, "model_id", "feature_set", "y_true", "y_pred", "label_available", "data_version", "signal_date", "label_end_date"]
    observed = pd.read_parquet(path, columns=columns)
    predictions = {}
    if set(observed.groupby(["model_id", "feature_set"]).groups) != set(RUNS):
        raise ValueError("预测实验集合与冻结配置不一致")
    for pair, block in observed.groupby(["model_id", "feature_set"], sort=False):
        block = block.sort_values(KEY).set_index(KEY)
        if (not block.index.equals(truth.index) or not block.label_available.eq(truth.label_available).all()
                or not np.array_equal(block.y_true.to_numpy(), truth.excess_return.to_numpy(), equal_nan=True)
                or not block.data_version.eq(truth.source_version).all()
                or not block.signal_date.eq(truth.signal_date).all() or not block.label_end_date.eq(truth.label_end_date).all()
                or not np.isfinite(block.y_pred).all()):
            raise ValueError(f"预测键、标签、时点或版本异常：{pair}")
        predictions[pair] = block.y_pred.to_numpy()
    return truth, predictions


def run(verified_predictions=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = ROOT / "outputs"
    dest = root / "evaluation"
    (dest / "figures").mkdir(parents=True, exist_ok=True)
    path = root / "predictions/oos_predictions.parquet"
    truth, predictions = validate_predictions(path) if verified_predictions is None else verified_predictions
    all_months = truth.index.get_level_values("label_month")
    if tuple(pd.PeriodIndex(all_months.unique().sort_values(), freq="M")) != tuple(pd.period_range("2012-01", "2026-06", freq="M")):
        raise ValueError("正式测试月份不完整")
    score = truth.label_available.to_numpy()
    actual = truth.loc[score, "excess_return"].reset_index(drop=True)
    months = pd.Index(all_months[score], name="label_month")
    coverage, ic_rows, metric_rows = [], [], []
    losses = {}
    late = months >= "2020-07"
    base = truth.groupby(level="label_month").label_available.agg(["size", "sum"])
    for model, group in RUNS:
        values = predictions[model, group][score]
        identity = dict(model_id=model, feature_set=group)
        errors = pd.DataFrame(dict(label_month=months, y=actual, pred=values))
        errors["squared_error"] = (errors.y - errors.pred) ** 2
        rows = []
        for month, frame in errors.groupby("label_month", sort=True):
            # IC 用当月共同的实际值和预测值，并列秩取平均。
            pearson = frame.y.corr(frame.pred) if frame.y.nunique() > 1 and frame.pred.nunique() > 1 else np.nan
            spearman = frame.y.rank().corr(frame.pred.rank()) if np.isfinite(pearson) else np.nan
            rows.append(dict(**identity, label_month=month, n=len(frame), pearson_ic=pearson, spearman_ic=spearman))
        ic_rows.extend(rows)
        losses[(model, group)] = errors.groupby("label_month").squared_error.mean()
        for sample, mask in [("ALL", np.ones(len(months), dtype=bool)), ("2012-01_to_2020-06", ~late), ("2020-07_to_2026-06", late)]:
            panel = pd.DataFrame(rows)
            relevant = panel.loc[panel.label_month.isin(months[mask])]
            row = dict(**identity, sample=sample, months=months[mask].nunique(), **pooled(actual[mask], values[mask]))
            for field in ("pearson_ic", "spearman_ic"):
                s = relevant[field].dropna()
                info = hac_mean(s)
                row[f"{field}_mean"], row[f"{field}_std"], row[f"{field}_months"] = info["mean"], s.std(ddof=1), len(s)
                row[f"{field}_p_hac_unadjusted"] = info["p_value"]
            metric_rows.append(row)
        for month, row in base.iterrows():
            coverage.append(dict(**identity, label_month=month, eligible=int(row["size"]), predicted=int(row["size"]),
                                 labels=int(row["sum"]), missing=int(row["size"] - row["sum"]),
                                 prediction_coverage=1., label_coverage=row["sum"] / row["size"]))
    metric = pd.DataFrame(metric_rows)
    monthly = pd.DataFrame(ic_rows)
    comparison = hypothesis_table(pd.DataFrame(losses))
    write_csv(metric, dest / "model_metrics.csv")
    write_csv(monthly, dest / "monthly_ic.csv")
    write_csv(comparison, dest / "hypothesis_tests.csv")
    write_csv(coverage, dest / "coverage.csv")

    plotted = metric.loc[metric['sample'].eq('ALL')].copy()
    labels = plotted.model_id + " / " + plotted.feature_set
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    ax.barh(labels, plotted.r2_oos * 100)
    ax.axvline(0, color="black", lw=.75)
    ax.set(xlabel="Pooled OOS R² (%)", title="PaperReplicationMl V1 | 2012-01 to 2026-06")
    fig.savefig(dest / "figures/oos_r2.png", dpi=160)
    plt.close(fig)
    table = ["| Model / features | Pooled OOS R² | MSE | MAE | Mean rank IC |", "| --- | ---: | ---: | ---: | ---: |"]
    for row in plotted.itertuples(index=False):
        table.append(f"| {row.model_id} / {row.feature_set} | {row.r2_oos:.6f} | {row.mse:.6f} | {row.mae:.6f} | {row.spearman_ic_mean:.6f} |")
    info = dict(source_sha256=fingerprint(path)[2], evaluation_version=fingerprint(Path(__file__))[2],
                prediction_rows=len(truth)*len(RUNS), eligible_asset_months=len(truth), label_rows=int(score.sum()),
                models=len(RUNS), months=months.nunique(), comparisons=len(comparison),
                significant_holm=int(comparison.reject_holm_5pct.sum()))
    (dest / "evaluation_metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (dest / "SUMMARY.md").write_text("# 样本外评价摘要\n\n" + "\n".join(table) + "\n\n" +
        f"共 {info['models']} 组、{info['months']} 月、{info['label_rows']:,} 个共同可评价资产月。"
        f" 19 项核心比较中，Holm 5% 显著 {info['significant_holm']} 项。\n", encoding="utf-8")
    print(f"Task 09 100% | {info['months']} months, {info['models']} groups, {info['significant_holm']} Holm rejections", flush=True)
    return info


if __name__ == "__main__":
    run()
