"""Task 05：按月末资格池计算缺失、特征分布与质量标记。"""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .audit_existing_data import PRICE, fingerprint
from .reconcile_csmar_history import ROOT, VERSION, write_csv


def price_observations(frame, prices):
    # 只取信号日原值。没有日期或代码的行保留缺失，不查找较早或较晚的价格。
    if not prices.index.is_unique or not prices.columns.is_unique:
        raise ValueError("价格日期或代码重复")
    dates = prices.index.get_indexer(frame.signal_date)
    columns = prices.columns.get_indexer(frame.asset)
    matched = (dates >= 0) & (columns >= 0)
    observed = np.full(len(frame), np.nan)
    observed[matched] = prices.to_numpy(copy=False)[dates[matched], columns[matched]]
    reason = np.select([dates < 0, columns < 0, np.isnan(observed), ~np.isfinite(observed), observed <= 0],
                       ["NO_PRICE_DATE", "NO_PRICE_CODE", "MISSING_PRICE", "NONFINITE_PRICE", "NONPOSITIVE_PRICE"], default="")
    return observed, reason


def describe(series, assets, positive=False):
    numeric = pd.to_numeric(series, errors="coerce")
    finite = np.isfinite(numeric)
    valid = finite & numeric.gt(0) if positive else finite
    data = numeric[valid]
    denom_assets = assets.nunique()
    distinct = data.nunique()
    result = dict(eligible_rows=len(series), valid_rows=len(data), missing_rows=int(series.isna().sum()),
                  invalid_rows=int((series.notna() & ~valid).sum()), coverage=len(data) / len(series),
                  eligible_assets=denom_assets, valid_assets=assets[valid].nunique(), zeros=int(data.eq(0).sum()),
                  distinct_values=int(distinct), duplicate_value_rows=len(data) - distinct,
                  std=data.std(ddof=0), negative=int(data.lt(0).sum()))
    quantiles = data.quantile([0, .01, .25, .5, .75, .99, 1])
    result.update(zip(["min", "p01", "p25", "median", "p75", "p99", "max"], quantiles))
    result["iqr"] = result["p75"] - result["p25"]
    result["asset_coverage"] = result["valid_assets"] / denom_assets
    return result


def draw_figures(dest, overview, by_field, names):
    months = pd.to_datetime(overview.prediction_month)
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    ax.plot(months, overview.age_eligible, label="A shares listed >1 year")
    ax.plot(months, overview.investable, label="Investable at signal")
    ax.plot(months, overview.price_valid_rows, label="Investable with price")
    ax.set(title="PaperReplicationMl V1 | signal universe, 2002-07 to 2026-05", ylabel="Stocks per month")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(dest / "monthly_universe.png", dpi=160)
    plt.close(fig)

    grid = by_field.pivot(index="field", columns="prediction_month", values="coverage").reindex(names)
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    heat = ax.imshow(grid, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_yticks(range(len(grid)), grid.index, fontsize=8)
    ticks = range(0, len(grid.columns), 24)
    ax.set_xticks(list(ticks), [grid.columns[i] for i in ticks], rotation=45, ha="right")
    ax.set(title="Finite values / investable stocks at the signal date")
    fig.colorbar(heat, ax=ax, label="Coverage")
    fig.savefig(dest / "monthly_feature_coverage.png", dpi=160)
    plt.close(fig)


def run():
    panel = ROOT / "outputs/panel"
    dest = ROOT / "outputs/eda"
    (dest / "figures").mkdir(parents=True, exist_ok=True)
    metadata = json.loads((panel / "universe_metadata.json").read_text(encoding="utf-8"))
    names = metadata["features"]
    snapshot = panel / "eligible_factor_snapshot.parquet"
    frame = pd.read_parquet(snapshot)
    overview = pd.read_csv(panel / "sample_attrition_monthly.csv")
    if len(frame) != metadata["eligible"] or frame.duplicated(["prediction_month", "asset"]).any():
        raise ValueError("EDA 输入与 Task 04 面板不一致")
    signal = overview.set_index("prediction_month").signal_date
    if not frame.signal_date.dt.strftime("%Y-%m-%d").eq(frame.prediction_month.map(signal)).all():
        raise ValueError("EDA 输入的信号日期与资格池错位")
    price_hash = fingerprint(PRICE)
    frame["teacher_price"], frame["price_flag"] = price_observations(frame, pd.read_pickle(PRICE))
    if fingerprint(PRICE) != price_hash:
        raise ValueError("读取期间价格文件发生变化")

    fields = [*names, "teacher_price"]
    statistics, flags = [], []
    for name in fields:
        positive = name == "teacher_price"
        for month, group in frame.groupby("prediction_month", sort=True):
            statistics.append(dict(period=month, field=name, **describe(group[name], group.asset, positive)))
        statistics.append(dict(period="ALL", field=name, **describe(frame[name], frame.asset, positive)))
        values = pd.to_numeric(frame[name], errors="coerce")
        finite = np.isfinite(values)
        raw = frame.loc[frame[name].notna() & ~finite, ["prediction_month", "signal_date", "asset", name]]
        flags.append(raw.rename(columns={name: "raw_value"}).assign(flag="NONFINITE_OR_NONNUMERIC", field=name))
        if finite.any():
            numeric = values[finite]
            for which, index in [("MIN", numeric.idxmin()), ("MAX", numeric.idxmax())]:
                sample = frame.loc[[index], ["prediction_month", "signal_date", "asset", name]]
                flags.append(sample.rename(columns={name: "raw_value"}).assign(flag=f"OBSERVED_{which}", field=name))

    price_issues = frame.loc[frame.price_flag.ne(""), ["prediction_month", "signal_date", "asset", "price_flag", "teacher_price"]]
    flags.append(price_issues.rename(columns={"price_flag": "flag", "teacher_price": "raw_value"}).assign(field="teacher_price"))
    rf = pd.read_csv(ROOT / f"outputs/data_audit/calendar_rf_coverage_{VERSION}.csv")
    rf = rf.loc[rf.prediction_month.isin(overview.prediction_month)].copy()
    flags.append(rf.loc[rf.prediction_month.le("2004-12"), ["prediction_month", "rf_record_date", "yield_percent"]]
                 .rename(columns={"yield_percent": "raw_value"}).assign(flag="EARLY_RF_PERIOD", field="raw_yield_percent"))
    early = pd.read_csv(ROOT / "outputs/data_audit/price_and_rf_audit.csv", low_memory=False)
    early = early.loc[early.category.eq("rf_jump_flag"), ["date", "raw_yield_percent", "change_bps"]]
    flags.append(early.rename(columns={"raw_yield_percent": "raw_value", "date": "rf_record_date"})
                 .assign(flag="RAW_YIELD_CHANGE_GT_50BP", field="raw_yield_percent"))
    labels = pd.DataFrame(statistics)
    by_field = labels.loc[labels.period.ne("ALL")].rename(columns={"period": "prediction_month"})
    wide = by_field.pivot(index="prediction_month", columns="field", values="coverage").add_prefix("coverage_")
    count = by_field.loc[by_field.field.eq("teacher_price"), ["prediction_month", "valid_rows"]].rename(columns={"valid_rows": "price_valid_rows"})
    price_reasons = price_issues.groupby(["prediction_month", "price_flag"]).size().unstack(fill_value=0).add_prefix("price_flag_")
    overview = (overview.merge(wide, on="prediction_month", validate="one_to_one")
                .merge(count, on="prediction_month", validate="one_to_one")
                .merge(price_reasons, on="prediction_month", how="left", validate="one_to_one")
                .merge(rf[["prediction_month", "rf_record_date", "yield_percent", "record_timing"]],
                       on="prediction_month", validate="one_to_one"))
    issue_columns = overview.columns.str.startswith("price_flag_")
    overview.loc[:, issue_columns] = overview.loc[:, issue_columns].fillna(0)
    write_csv(overview, dest / "monthly_coverage.csv")
    write_csv(labels, dest / "feature_distribution.csv")
    quality = pd.concat(flags, ignore_index=True)
    write_csv(quality, dest / "data_quality_flags.csv")
    draw_figures(dest / "figures", overview, by_field, names)
    meta = dict(run=metadata["run"], window=metadata["window"], snapshot_sha256=fingerprint(snapshot)[2],
                price_sha256=price_hash[2], source_factor_sha256=metadata["factor_sha256"], rows=len(frame),
                features=len(names), flags=quality.flag.value_counts().to_dict())
    (dest / "eda_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run()
