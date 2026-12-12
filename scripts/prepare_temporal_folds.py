"""Task 07：月内横截面排序、严格时间折和训练折参数。"""

import json

import numpy as np
import pandas as pd

from .audit_existing_data import ROOT, fingerprint
from .reconcile_csmar_history import write_csv


def cross_sectional_ranks(frame, columns):
    # 只看当期已合格预测池：并列取平均秩，单个有效值映射为 0，缺失保留。
    values = frame[columns].where(np.isfinite(frame[columns]))
    groups = values.groupby(frame.prediction_month, sort=False)
    rank = groups.rank(method="average")
    count = groups.transform("count")
    adjusted = (2 * (rank - 1) / (count - 1) - 1).mask(count.eq(1) & values.notna(), 0.)
    return adjusted


def window_for_year(frame, year):
    v_begin, t_begin = f"{year - 3}-01", f"{year}-01"
    month = frame.label_month
    train = month.lt(v_begin)
    validation = month.between(v_begin, f"{year - 1}-12")
    test = month.between(t_begin, f"{year}-12")
    if not train.any() or not validation.any() or not test.any():
        raise ValueError(f"{year} 不满足冻结训练、验证或测试期")
    validate_asof = frame.loc[validation, "signal_date"].min()
    test_asof = frame.loc[test, "signal_date"].min()
    date = frame.label_available_date
    mask = {
        "training": train, "validation": validation, "test": test,
        "fit_validation": train & date.lt(validate_asof),
        "score_validation": validation & date.lt(test_asof),
        "refit_oos": (train | validation) & date.lt(test_asof),
        "score_oos": test & frame.label_available,
    }
    return mask, validate_asof, test_asof


def fit_parameters(training, columns):
    subset = training[columns]
    medians = subset.median()
    if medians.isna().any():
        raise ValueError(f"训练折有全缺失字段：{medians.index[medians.isna()].tolist()}")
    filled = subset.fillna(medians)
    scale = filled.std(ddof=0).replace(0., 1.)
    return {"median": medians.to_dict(), "mean": filled.mean().to_dict(), "scale": scale.to_dict()}


def apply_parameters(rows, columns, fitted, standardize=False):
    # 预处理器仅应用训练得到的参数。树、OLS 及 scale=False 的 PLS 直接使用秩和填补值。
    data = rows[columns].fillna(pd.Series(fitted["median"]).reindex(columns))
    if standardize:
        data = (data - pd.Series(fitted["mean"]).reindex(columns)) / pd.Series(fitted["scale"]).reindex(columns)
    return data.to_numpy(dtype=np.float64)


def main():
    root = ROOT / "outputs"
    dest = root / "splits"
    dest.mkdir(parents=True, exist_ok=True)
    input_path = root / "panel/model_panel.parquet"
    info = json.loads((root / "metadata/task06.json").read_text(encoding="utf-8"))
    frame = pd.read_parquet(input_path)
    if (len(frame) != info["observation_rows"] or frame.duplicated(["prediction_month", "asset"]).any() or
            not frame.feature_asof_date.le(frame.signal_date).all() or not frame.label_end_date.gt(frame.signal_date).all() or
            not frame.label_available.eq(frame.label_available_date.notna()).all()):
        raise ValueError("输入的 PIT 日期、标签可用性或预测池不一致")
    columns = info["feature_sets"]["F3"]
    frame[columns] = cross_sectional_ranks(frame, columns)
    params, summaries = {}, []
    for year in range(2012, int(frame.label_month.max()[:4]) + 1):
        masks, validation_at, test_at = window_for_year(frame, year)
        params[str(year)] = {}
        for scope, flags in masks.items():
            block = frame.loc[flags]
            if block.empty:
                raise ValueError(f"{year} {scope} 无可用样本")
            summary = dict(test_year=year, partition=scope, first_label_month=block.label_month.min(),
                           last_label_month=block.label_month.max(), months=block.label_month.nunique(),
                           rows=len(block), assets=block.asset.nunique(), labels=int(block.label_available.sum()),
                           max_availability_date=block.label_available_date.max(), validation_fit_cutoff=validation_at, oos_fit_cutoff=test_at)
            summaries.append(summary)
            if scope in ("fit_validation", "refit_oos"):
                params[str(year)][scope] = dict(n_rows=len(block), label_start=summary["first_label_month"],
                                                label_end=summary["last_label_month"], **fit_parameters(block, columns))
        if (frame.loc[masks["validation"], "label_month"].nunique() != 36 or
                not frame.loc[masks["fit_validation"], "label_available_date"].lt(validation_at).all() or
                not frame.loc[masks["score_validation"] | masks["refit_oos"], "label_available_date"].lt(test_at).all() or
                (masks["training"] & masks["validation"]).any() or ((masks["training"] | masks["validation"]) & masks["test"]).any()):
            raise ValueError(f"{year} 时间折出现可得期或分区错误")
    frame.to_parquet(dest / "ranked_panel.parquet", index=False)
    write_csv(summaries, dest / "fold_manifest.csv")
    record = dict(version=info["version"], panel_sha256=fingerprint(input_path)[2],
                  ranked_sha256=fingerprint(dest / "ranked_panel.parquet")[2], feature_sets=info["feature_sets"],
                  signal_rank="eligible cross-section, average ties, single=0; no label filtering",
                  fills="training-label rows only, per-column median", scaled_models=["Ridge", "Lasso", "Huber"],
                  time_cutoff="label_available_date strictly before validation or OOS first signal",
                  folds=params)
    (dest / "preprocessing_manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"{len(params)} annual folds, {len(summaries)} partition records, {len(frame)} asset-months", flush=True)


if __name__ == "__main__":
    main()
