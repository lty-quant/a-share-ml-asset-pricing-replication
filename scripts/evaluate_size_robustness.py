"""Task 11 的 H3、H6：对齐冻结预测、先构造信号日市值组、再做描述性评分。"""

import json

import numpy as np
import pandas as pd

from .audit_existing_data import ROOT, fingerprint
from .evaluate_oos_models import BASE_MODELS, RUNS, pooled


KEY = ["asset", "signal_date"]
PERIODS = {
    "paper_comparable": ("2012-01", "2020-06"),
    "extended": ("2012-01", "2026-06"),
    "post_paper": ("2020-07", "2026-06"),
}
GROUPS = {"H3": ("Small tercile", "Middle tercile", "Large tercile"),
          "H6": ("Bottom 30%", "Top 70%")}
SMOKE = ["2012-01", "2020-06", "2020-07", "2026-06"]


def assign_size_groups(pool):
    # 输入只含事前键及市值秩。对同月同秩公司用代码字典序固定边界。
    if not pool.index.is_unique:
        raise ValueError("市值分组键重复")
    rank = pool.proxy_mktcap
    if (~rank.dropna().between(-1.0000000001, 1.0000000001)).any():
        raise ValueError("proxy_mktcap 不是冻结的 [-1, 1] 截面市值秩")
    valid = pool.loc[rank.notna()].reset_index().sort_values(["signal_date", "proxy_mktcap", "asset"])
    g = valid.groupby("signal_date", sort=False)
    position, size = g.cumcount(), g.proxy_mktcap.transform("size")
    valid["H6"] = np.where(position < size * 3 // 10, GROUPS["H6"][0], GROUPS["H6"][1])
    valid["H3"] = np.select([position < size // 3, position < size * 2 // 3], GROUPS["H3"][:2], default=GROUPS["H3"][2])
    membership = pool.join(valid.set_index(KEY)[["H3", "H6"]], validate="one_to_one")
    return membership.assign(H3=membership.H3.fillna("MARKET_CAP_MISSING"), H6=membership.H6.fillna("MARKET_CAP_MISSING"))


def validate_model(block, truth, pair):
    block = block.set_index(KEY).sort_index()
    labeled = truth.label_available.to_numpy(dtype=bool)
    forecasts = block.y_pred.to_numpy(dtype=float, na_value=np.nan)
    if (not block.index.equals(truth.index) or not block.label_month.eq(truth.label_month).fillna(False).all() or
            not block.label_available.eq(truth.label_available).fillna(False).all() or
            not block.data_version.eq(truth.source_version).fillna(False).all() or
            not block.label_end_date.eq(truth.label_end_date).fillna(False).all() or
            not np.array_equal(block.y_true.to_numpy(dtype=float, na_value=np.nan), truth.excess_return.to_numpy(dtype=float, na_value=np.nan), equal_nan=True) or
            not np.isfinite(forecasts).all() or not np.array_equal(labeled, np.isfinite(truth.excess_return.to_numpy(dtype=float, na_value=np.nan)))):
        raise ValueError(f"预测键、时点、版本或共同有效标签不一致：{pair}")
    return forecasts


def load_frozen(smoke):
    base = ROOT / "outputs"
    source, ranked = base / "predictions/oos_predictions.parquet", base / "splits/ranked_panel.parquet"
    x_path = base / "features/X_monthly.parquet"
    expected_pred = json.loads((base / "evaluation/evaluation_metadata.json").read_text(encoding="utf-8"))
    expected_rank = json.loads((base / "splits/preprocessing_manifest.json").read_text(encoding="utf-8"))
    inputs = {p.relative_to(ROOT).as_posix(): fingerprint(p)[2] for p in (source, ranked, x_path)}
    if inputs[source.relative_to(ROOT).as_posix()] != expected_pred["source_sha256"] or inputs[ranked.relative_to(ROOT).as_posix()] != expected_rank["ranked_sha256"]:
        raise ValueError("OOS 或 ranked panel 的指纹与既有验收不一致")
    filters = [("label_month", "in", SMOKE)] if smoke else [("label_month", ">=", "2012-01")]
    forecast = pd.read_parquet(source, columns=[*KEY, "label_month", "label_end_date", "model_id", "feature_set", "y_true", "y_pred", "label_available", "data_version"], filters=filters)
    # 先由预测长表只提取一次唯一键，再与 PIT panel 一对一匹配。
    keys = pd.MultiIndex.from_frame(forecast[KEY].drop_duplicates()).sort_values()
    truth = pd.read_parquet(ranked, columns=[*KEY, "label_month", "label_end_date", "feature_asof_date", "proxy_mktcap", "label_available", "excess_return", "source_version"], filters=filters).set_index(KEY).sort_index()
    if (not keys.equals(truth.index) or not truth.index.is_unique or truth.label_available.isna().any() or
            not truth.feature_asof_date.eq(keys.get_level_values("signal_date")).all() or
            not truth.label_end_date.gt(keys.get_level_values("signal_date")).all()):
        raise ValueError("市场规模输入键、特征可得时间或收益端点异常")
    if not smoke and (len(keys) != expected_pred["eligible_asset_months"] or truth.label_available.sum() != expected_pred["label_rows"]):
        raise ValueError("共同预测样本或有效评分样本数与独立验收不一致")
    # 原尺度只用于审计方向和并列，不进入分组或计算替代市值。
    raw = pd.read_parquet(x_path, columns=[*KEY, "proxy_mktcap"], filters=filters).set_index(KEY).sort_index()
    if not raw.index.equals(keys):
        raise ValueError("独立核对市值排序方向时，原尺度键与预测键不一致")
    grouped_caps = raw.proxy_mktcap.groupby(level="signal_date")
    count = grouped_caps.transform("count")
    values = (2 * (grouped_caps.rank(method="average") - 1) / (count - 1) - 1).mask(count.eq(1) & raw.proxy_mktcap.notna(), 0.)
    if not np.allclose(values, truth.proxy_mktcap, atol=1e-12, rtol=0, equal_nan=True):
        raise ValueError("信号日市值方向或并列秩与原尺度冲突")
    membership = assign_size_groups(truth[["proxy_mktcap"]]).join(truth[["label_month", "label_available"]], validate="one_to_one")
    expected_months = SMOKE if smoke else pd.period_range("2012-01", "2026-06", freq="M").astype(str).tolist()
    if sorted(truth.label_month.unique()) != expected_months:
        raise ValueError("正式 OOS 评价月份缺失")
    groups = forecast.groupby(["model_id", "feature_set"], sort=False)
    if set(groups.groups) != set(RUNS):
        raise ValueError("冻结预测文件中的模型组合与 Task 08 不一致")
    forecasts = {pair: validate_model(block, truth, pair) for pair, block in groups}
    return truth, membership, forecasts, inputs


def score_size_groups(truth, membership, forecasts):
    monthly_ic, summaries, audit = [], [], []
    score = membership.reset_index().assign(y=truth.excess_return.to_numpy(dtype=float, na_value=np.nan))
    for scheme, names in GROUPS.items():
        for (date, month, label), block in score.groupby(["signal_date", "label_month", scheme], sort=True):
            labeled = int(block.label_available.sum())
            audit.append(dict(analysis=scheme, signal_date=date, label_month=month, size_group=label,
                              eligible_asset_months=len(block), available_labels=labeled,
                              scored_asset_months=labeled if label in names else 0))
        for name in names:
            assigned = score.loc[score[scheme].eq(name)]
            verified = assigned.loc[assigned.label_available, ["asset", "label_month", "y"]].copy()
            for (model, feature), estimate in forecasts.items():
                if scheme == "H3" and feature == "F1":
                    continue
                evaluated = verified.assign(pred=estimate[verified.index])
                # 秩相关只用已形成组别中的共同标签，常数列的相关系数留空。
                cells = []
                for month, block in evaluated.groupby("label_month", sort=True):
                    rank_ic = block.y.rank().corr(block.pred.rank()) if block.y.nunique() > 1 and block.pred.nunique() > 1 else np.nan
                    cells.append(dict(analysis=scheme, model_id=model, feature_set=feature, size_group=name,
                                      label_month=month, n=len(block), rank_ic=rank_ic))
                monthly_ic.extend(cells)
                ic = pd.DataFrame(cells, columns=["label_month", "rank_ic"])
                for period, (first, last) in PERIODS.items():
                    block = evaluated.loc[evaluated.label_month.between(first, last)]
                    predicted = assigned.loc[assigned.label_month.between(first, last)]
                    ranks = ic.loc[ic.label_month.between(first, last), "rank_ic"].dropna()
                    stats = pooled(block.y.to_numpy(), block.pred.to_numpy())
                    summaries.append(dict(analysis=scheme, model_id=model, feature_set=feature, size_group=name, period=period,
                                          first_month=first, last_month=last, **stats,
                                          eligible_asset_months=len(predicted), coverage=len(block)/len(predicted) if len(predicted) else np.nan,
                                          valid_months=block.label_month.nunique(), eligible_months=predicted.label_month.nunique(),
                                          eligible_assets=predicted.asset.nunique(), valid_assets=block.asset.nunique(),
                                          mean_rank_ic=ranks.mean(), positive_rank_ic_share=ranks.gt(0).mean(), valid_rank_ic_months=len(ranks)))
    summarized, audit = pd.DataFrame(summaries), pd.DataFrame(audit)
    audit["coverage"] = audit.scored_asset_months / audit.eligible_asset_months
    return summarized, audit, pd.DataFrame(monthly_ic)


def h3_differences(scores):
    block = scores.loc[scores.analysis.eq("H3") & scores.model_id.isin(BASE_MODELS)]
    rows = []
    for (model, period, group), pair in block.groupby(["model_id", "period", "size_group"], sort=False):
        features = pair.set_index("feature_set")
        a, b = features.loc["F3"], features.loc["F2"]
        if a.n != b.n or a.valid_months != b.valid_months:
            raise ValueError("H3 两个特征组的评分样本不同")
        for metric in ["r2_oos", "mse", "mae", "mean_rank_ic"]:
            rows.append(dict(analysis="H3", comparison="F3_minus_F2", model_id=model, period=period, size_group=group,
                             metric=metric, estimate=a[metric], baseline=b[metric], delta=a[metric]-b[metric],
                             n_asset_months=a.n, n_months=a.valid_months, classification="exploratory"))
    return pd.DataFrame(rows)


def h6_output(scores):
    table = scores.loc[scores.analysis.eq("H6")].copy()
    keys = ["period", "size_group", "feature_set"]
    ols = table.loc[table.model_id.eq("OLS"), keys + ["r2_oos", "mean_rank_ic", "n"]].rename(
        columns={"r2_oos": "ols_r2_oos", "mean_rank_ic": "ols_mean_rank_ic", "n": "ols_n"})
    table = table.merge(ols, on=keys, validate="many_to_one")
    if len(table) != 90 or not table.n.eq(table.ols_n).all():
        raise ValueError("H6 没有完整的三时期、两市值组、15 个同样本实验")
    return table.assign(r2_oos_minus_ols=table.r2_oos-table.ols_r2_oos,
                        rank_ic_minus_ols=table.mean_rank_ic-table.ols_mean_rank_ic,
                        classification="descriptive_approved_after_main_oos")
