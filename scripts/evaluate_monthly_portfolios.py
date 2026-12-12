"""Task 10：用冻结的 OOS 预测和原尺度信号日市值计算论文式月度组合。"""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .audit_existing_data import ROOT, fingerprint
from .evaluate_oos_models import RUNS
from .reconcile_csmar_history import write_csv
from .train_oos_models import git_version


KEY = ["asset", "signal_date"]
COSTS = (0, 20, 40, 60, 80)
SMOKE = ["2012-01", "2012-02", "2012-03", "2019-01", "2019-02", "2019-03", "2026-06"]
LOCAL = timezone(timedelta(hours=8))


def deciles(stocks):
    # 分组先于标签与市值缺失检查；低到高，余数分配至靠前组。
    ordered = stocks.sort_values(["y_pred", "asset"], ignore_index=True)
    size, extra = divmod(len(ordered), 10)
    ordered["decile"] = np.repeat(np.arange(1, 11), size + (np.arange(10) < extra))
    return ordered


def holdings(stocks, method, rf, old):
    # 市值缺失时无法核算整个目标组的权重，保留成员和缺失证据。
    market_caps = stocks.set_index("asset").market_cap
    missing_cap = market_caps.isna() | ~np.isfinite(market_caps) | market_caps.le(0)
    target_ok = method == "EW" or not missing_cap.any()
    if not target_ok:
        return pd.Series(np.nan, index=market_caps.index), None, dict(
            target_status="MARKET_CAP_UNAVAILABLE", missing_cap=int(missing_cap.sum()), n_holdings=len(stocks), cash_weight=np.nan,
            missing_label_weight=np.nan, largest_weight=np.nan, hhi=np.nan, weighted_market_cap=np.nan,
            gross_return=np.nan, gross_status="TARGET_UNAVAILABLE", buy=np.nan, sell=np.nan, turnover_status="TARGET_UNAVAILABLE")
    if stocks.empty:
        target, realized, cash = pd.Series(dtype=float), pd.Series(dtype=float), 1.
    else:
        target = market_caps / market_caps.sum() if method == "VW" else pd.Series(1. / len(stocks), index=market_caps.index)
        realized = stocks.set_index("asset").total_return
        cash = 0.
    # nullable Float64 的 isfinite 在缺失处仍为 NA，必须显式归入缺失持仓。
    missing_label = realized.isna() | ~np.isfinite(realized)
    missing_weight = target[missing_label].sum()
    gross = float(target @ realized + cash * rf) if not missing_label.any() else np.nan
    if old is None:
        buy, sell, turnover_status = np.nan, np.nan, "PREVIOUS_DRIFT_UNAVAILABLE"
    else:
        difference = target.subtract(old, fill_value=0.)
        buy, sell, turnover_status = difference.clip(lower=0).sum(), -difference.clip(upper=0).sum(), "OK"
    # 现金不计交易成本。调仓前证券权重相对含应计现金的组合 NAV 漂移。
    following = target * (1 + realized) / (1 + gross) if np.isfinite(gross) and gross > -1 else None
    weighted_cap = float(target @ market_caps) if len(target) and not missing_cap.any() else np.nan
    return target, following, dict(
        target_status="CASH_ONLY" if cash else "OK", missing_cap=int(missing_cap.sum()), n_holdings=len(stocks), cash_weight=cash,
        missing_label_weight=float(missing_weight), largest_weight=float(max(target.max(), 0.)) if len(target) else 0.,
        hhi=float((target ** 2).sum()), weighted_market_cap=weighted_cap, gross_return=gross,
        gross_status="OK" if np.isfinite(gross) else "HOLDING_RETURN_UNAVAILABLE", buy=buy, sell=sell, turnover_status=turnover_status)


def returns_and_weights(stocks, model, feature, benchmark=False):
    strategies = [("EW", 0)] if benchmark else [(method, decile) for method in ("VW", "EW") for decile in range(1, 11)]
    previous_month = None
    previous = {strategy: pd.Series(dtype=float) for strategy in strategies}
    summary, weight_blocks = [], []
    for month, month_rows in stocks.groupby("label_month", sort=True):
        month_period = pd.Period(month, "M")
        if previous_month is not None and previous_month + 1 != month_period:
            previous = dict.fromkeys(strategies)
        previous_month = month_period
        ordered = month_rows.reset_index(drop=True).copy() if benchmark else deciles(month_rows)
        if benchmark:
            ordered["decile"] = 0
        ordered["target_weight_vw"] = np.nan
        ordered["target_weight_ew"] = np.nan
        if ordered.rf_return.nunique() != 1 or ordered.signal_date.nunique() != 1 or ordered.label_end_date.nunique() != 1:
            raise ValueError(f"{month} 出现多个 RF、信号日或收益端点")
        partition = {k: d for k, d in ordered.groupby("decile", sort=False)}
        rf = float(ordered.rf_return.iloc[0])
        date = {"label_month": month, "signal_date": ordered.signal_date.iloc[0], "label_end_date": ordered.label_end_date.iloc[0], "rf_return": rf}
        for method, d in strategies:
            part = partition.get(d, ordered.head(0))
            weights, previous[method, d], stats = holdings(part, method, rf, previous[method, d])
            ordered.loc[part.index, f"target_weight_{method.lower()}"] = weights.to_numpy()
            summary.append(dict(model_id=model, feature_set=feature, weight_method=method, portfolio="1/N" if benchmark else f"D{d}", **date, **stats))
        weight_blocks.append(ordered.assign(model_id=model, feature_set=feature))
    return pd.DataFrame(summary), pd.concat(weight_blocks, ignore_index=True)


def apply_costs(monthly):
    blocks = []
    for bps in COSTS:
        one_way = bps / 20_000
        cost = one_way * monthly.turnover_two_way if bps else pd.Series(0., index=monthly.index)
        missing = monthly.turnover_status.eq("NOT_APPLICABLE")
        cost = cost.mask(missing)
        net = (1 - cost) * (1 + monthly.gross_return) - 1
        blocks.append(monthly.assign(cost_bps=bps, one_way_rate=one_way, cost_fraction=cost, net_return=net))
    return pd.concat(blocks, ignore_index=True)


def path_metrics(values, rf, turnover):
    wealth = (1 + values).cumprod()
    peak = wealth.cummax().clip(lower=1.)
    valid_turnover = turnover.dropna()
    excess = values - rf
    ratio = excess.std(ddof=1)
    return dict(cumulative=float(wealth.iloc[-1] - 1), annualized=float(wealth.iloc[-1] ** (12 / len(values)) - 1),
                volatility=float(values.std(ddof=1) * np.sqrt(12)),
                sharpe=float(np.sqrt(12) * excess.mean() / ratio) if np.isfinite(ratio) and ratio > 0 else np.nan,
                max_drawdown=float((wealth / peak - 1).min()),
                mean_turnover=float(valid_turnover.mean()) if len(valid_turnover) else np.nan)


def add_nav_and_metrics(table):
    group_cols = ["model_id", "feature_set", "weight_method", "portfolio", "cost_bps"]
    output, metrics = [], []
    for group, rows in table.groupby(group_cols, sort=False):
        rows = rows.sort_values("label_month").copy()
        identity = dict(zip(group_cols, group))
        track = identity["portfolio"] != "D10-D1"
        computed = rows.net_return.notna() if track else rows.gross_return.notna() & (identity["cost_bps"] == 0)
        ordinals = pd.Series(pd.PeriodIndex(rows.label_month, freq="M").asi8, index=rows.index)
        prior_break = (~computed) | ordinals.diff().ne(1)
        rows["nav_segment"] = prior_break.cumsum().where(computed & track)
        rows["nav_within_segment"] = (1 + rows.net_return).groupby(rows.nav_segment).cumprod()
        output.append(rows)
        coverage = dict(months=len(rows), calculated=int(computed.sum()), missing=int((~computed).sum()),
                        first_month=rows.label_month.iloc[0], last_month=rows.label_month.iloc[-1])
        obs = rows.loc[computed]
        complete = computed.all() and rows.nav_segment.nunique() == 1
        top = dict(**identity, scope="full_window", **coverage,
                   mean_monthly=(obs.net_return if track else obs.gross_return).mean(),
                   status="COMPLETE" if complete else "GAP_OR_UNAVAILABLE")
        if not track:
            top["status"] = "DIAGNOSTIC_NO_NAV" if identity["cost_bps"] == 0 else "NOT_APPLICABLE"
        elif complete:
            top.update(path_metrics(rows.net_return, rows.rf_return, rows.turnover_two_way))
        metrics.append(top)
        if track and not complete:
            for _, segment in obs.groupby("nav_segment"):
                metrics.append(dict(**identity, scope="valid_segment", status="SEGMENT_ONLY", months=len(segment), calculated=len(segment), missing=0,
                                    first_month=segment.label_month.min(), last_month=segment.label_month.max(), mean_monthly=segment.net_return.mean(),
                                    **path_metrics(segment.net_return, segment.rf_return, segment.turnover_two_way)))
    return pd.concat(output, ignore_index=True), pd.DataFrame(metrics)


def read_inputs(smoke):
    base = ROOT / "outputs"
    predictions = base / "predictions/oos_predictions.parquet"
    labels = base / "labels/y_monthly.parquet"
    features = base / "features/X_monthly.parquet"
    columns = [*KEY, "label_month", "label_end_date", "model_id", "feature_set", "y_true", "y_pred", "label_available", "data_version"]
    filters = [("label_month", "in", SMOKE)] if smoke else None
    forecast = pd.read_parquet(predictions, columns=columns, filters=filters)
    y = pd.read_parquet(labels, columns=[*KEY, "label_month", "label_end_date", "rf_quote_date", "rf_return", "total_return", "excess_return", "label_available", "label_missing_reason", "source_version"], filters=filters)
    x = pd.read_parquet(features, columns=[*KEY, "feature_asof_date", "label_month", "proxy_mktcap", "source_version"], filters=filters)
    x = x.rename(columns={"proxy_mktcap": "market_cap"})
    y, x = [part.loc[part.label_month.ge("2012-01")].set_index(KEY).sort_index() for part in [y, x]]
    if (not x.index.is_unique or not x.index.equals(y.index) or not x.source_version.eq(y.source_version).all() or
            not x.label_month.eq(y.label_month).all() or not x.feature_asof_date.eq(x.index.get_level_values("signal_date")).all() or
            not y.rf_quote_date.lt(y.index.get_level_values("signal_date")).all() or not np.isfinite(y.rf_return).all() or
            not y.label_end_date.gt(y.index.get_level_values("signal_date")).all() or
            not np.isfinite(y.total_return).eq(y.label_available).all() or y.total_return.lt(-1).any()):
        raise ValueError("市值、总收益、RF 和信号日的冻结输入不一致")
    combined = y.assign(market_cap=x.market_cap)
    config = {p.relative_to(ROOT).as_posix(): fingerprint(p)[2] for p in (predictions, labels, features)}
    accepted = json.loads((base / "evaluation/evaluation_metadata.json").read_text(encoding="utf-8"))
    if config[predictions.relative_to(ROOT).as_posix()] != accepted["source_sha256"]:
        raise ValueError("OOS 指纹与 Task 09 的正式评价记录不同")
    return forecast, combined, config


def benchmark_rows(anchors, levels=None, kind=None):
    # 指数严格使用同一信号日和收益端点。不前填、不拼接两类指数。
    rows = anchors.copy()
    rows["gross_return"], rows["gross_status"] = np.nan, "BENCHMARK_SERIES_UNAVAILABLE"
    if levels is not None:
        close = levels.set_index("trade_date").close
        if close.index.hasnans or not close.index.is_unique or not np.isfinite(close).all() or close.le(0).any():
            raise ValueError("CSI 300 指数点位存在重复日期或无效值")
        rows["gross_return"] = rows.label_end_date.map(close) / rows.signal_date.map(close) - 1
        rows["gross_status"] = np.where(rows.gross_return.notna(), "OK", "BENCHMARK_ENDPOINT_UNAVAILABLE")
    name = {None: "CSI300", "total_return": "CSI300_TOTAL_RETURN", "price": "CSI300_PRICE"}[kind]
    return rows.assign(model_id="benchmark", feature_set="NA", weight_method="NA", portfolio=name,
                       target_status="NOT_APPLICABLE", turnover_status="NOT_APPLICABLE")


def run(dest, smoke, benchmark_csv=None, benchmark_kind=None):
    start = datetime.now(LOCAL)
    dest.mkdir(parents=True, exist_ok=True)
    forecast, label, inputs = read_inputs(smoke)
    expected_months = SMOKE if smoke else pd.period_range("2012-01", "2026-06", freq="M").astype(str).tolist()
    if sorted(label.label_month.unique()) != expected_months:
        raise ValueError("组合月份与已验收 OOS 区间不一致")
    grouped = forecast.groupby(["model_id", "feature_set"], sort=True)
    if set(grouped.groups) != set(RUNS):
        raise ValueError("预测文件的 15 组实验不完整")
    portions = []
    writer = None
    weights_path = dest / "monthly_weights.tmp.parquet"
    try:
        for (model, feature), part in grouped:
            block = part.set_index(KEY).sort_index()
            if (not block.index.equals(label.index) or not block.label_month.eq(label.label_month).all() or
                    not block.label_end_date.eq(label.label_end_date).all() or not block.label_available.eq(label.label_available).all() or
                    not block.data_version.eq(label.source_version).all() or not np.isfinite(block.y_pred).all() or
                    not np.array_equal(block.y_true.to_numpy(), label.excess_return.to_numpy(), equal_nan=True)):
                raise ValueError(f"预测覆盖、标签、版本或日期不同：{model}/{feature}")
            joined = label.assign(y_pred=block.y_pred).reset_index()
            ret, w = returns_and_weights(joined, model, feature)
            portions.append(ret)
            table = pa.Table.from_pandas(w, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(weights_path, table.schema, compression="zstd")
            writer.write_table(table)
        base_return, base_weights = returns_and_weights(label.reset_index().assign(y_pred=np.nan), "benchmark", "NA", benchmark=True)
        writer.write_table(pa.Table.from_pandas(base_weights, preserve_index=False).cast(writer.schema))
    finally:
        if writer is not None:
            writer.close()
    weights_path.replace(dest / "monthly_weights.parquet")
    monthly = pd.concat([*portions, base_return], ignore_index=True)
    join_keys = ["model_id", "feature_set", "weight_method", "label_month", "signal_date", "label_end_date", "rf_return"]
    spread = monthly.loc[monthly.portfolio.eq("D10"), join_keys + ["gross_return"]].merge(
        monthly.loc[monthly.portfolio.eq("D1"), join_keys + ["gross_return"]], on=join_keys, validate="one_to_one")
    spread["gross_return"] = spread.pop("gross_return_x") - spread.pop("gross_return_y")
    spread = spread.assign(portfolio="D10-D1", gross_status=np.where(spread.gross_return.notna(), "OK", "LEG_UNAVAILABLE"),
                           target_status="NOT_APPLICABLE", turnover_status="NOT_APPLICABLE")
    levels = None
    if benchmark_csv is not None:
        preview = benchmark_csv.resolve()
        inputs[preview.relative_to(ROOT).as_posix()] = fingerprint(preview)[2]
        levels = pd.read_csv(preview, usecols=["trade_date", "close"], parse_dates=["trade_date"])
        if fingerprint(preview)[2] != inputs[preview.relative_to(ROOT).as_posix()]:
            raise ValueError("读取期间本地指数文件发生变化")
    anchors = base_return[["label_month", "signal_date", "label_end_date", "rf_return"]]
    benchmark = benchmark_rows(anchors, levels, benchmark_kind)
    monthly = pd.concat([monthly, spread, benchmark], ignore_index=True)
    monthly["turnover_two_way"] = monthly.buy + monthly.sell
    monthly["turnover_half_two_way"] = monthly.turnover_two_way / 2
    cost_table = apply_costs(monthly)
    zero_spread = cost_table.portfolio.str.startswith("CSI300") | (cost_table.portfolio.eq("D10-D1") & cost_table.cost_bps.ne(0))
    cost_table = cost_table.loc[~zero_spread].copy()
    cost_table = pd.concat([cost_table, benchmark.assign(cost_bps=0, one_way_rate=np.nan, cost_fraction=np.nan, net_return=benchmark.gross_return)], ignore_index=True)
    paths, metrics = add_nav_and_metrics(cost_table)
    write_csv(monthly, dest / "monthly_returns.csv")
    write_csv(monthly[join_keys + ["portfolio", "buy", "sell", "turnover_two_way", "turnover_half_two_way", "turnover_status"]], dest / "turnover.csv")
    write_csv(paths, dest / "cost_scenarios.csv")
    write_csv(metrics, dest / "performance_metrics.csv")
    if not smoke:
        plot(monthly, dest)
    benchmark_valid = int(benchmark.gross_return.notna().sum())
    info = dict(status="COMPUTED" if benchmark_valid == len(anchors) else "BLOCKED_CSI300", started_at=start.isoformat(), ended_at=datetime.now(LOCAL).isoformat(),
                smoke=smoke, git=git_version(), source_versions=sorted(label.source_version.unique().tolist()),
                inputs=inputs, script_sha256=fingerprint(Path(__file__))[2], costs=list(COSTS), random_seed=None,
                first_month=label.label_month.min(), last_month=label.label_month.max(), months=int(label.label_month.nunique()),
                asset_months=len(label), models=len(RUNS), weight_rows=len(forecast)+len(label),
                missing_cap_rows=int(label.market_cap.isna().sum()), monthly_rows=len(monthly),
                benchmark_return_rows=benchmark_valid, benchmark_kind=benchmark_kind,
                benchmark_status="COMPLETE" if benchmark_valid == len(anchors) else "BENCHMARK_SERIES_OR_ENDPOINTS_UNAVAILABLE")
    (dest / "metadata.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    full_window = metrics.loc[metrics.scope.eq("full_window") & metrics.cost_bps.isin([0, 40]) &
                              (metrics.portfolio.isin(["D10", "1/N"]) | metrics.portfolio.str.startswith("CSI300"))]
    records = ["# Task 10 本地可计算部分", "", "| 实验 | 权重 | 组合 | 成本 bp | 有效月 | 总月数 |", "| --- | --- | --- | ---: | ---: | ---: |"]
    records.extend(f"| {r.model_id}/{r.feature_set} | {r.weight_method} | {r.portfolio} | {r.cost_bps} | {r.calculated} | {r.months} |"
                   for r in full_window.itertuples(index=False))
    (dest / "SUMMARY.md").write_text("\n".join(records) + "\n", encoding="utf-8")
    print(f"Task 10 | models={len(RUNS)}, months={info['months']}, weights={info['weight_rows']}, status={info['status']}", flush=True)


def plot(monthly, dest):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = dest / "figures"
    figures.mkdir(exist_ok=True)
    d10 = monthly.loc[monthly.portfolio.eq("D10")].assign(available=lambda x: x.gross_return.notna())
    coverage = d10.groupby(["model_id", "feature_set", "weight_method"]).available.mean().unstack()
    coverage.index = [" / ".join(k) for k in coverage.index]
    ax = coverage.plot.barh(figsize=(8, 6))
    ax.set(xlabel="Evaluable share of months", title="D10 gross-return coverage")
    ax.figure.tight_layout()
    ax.figure.savefig(figures / "d10_coverage.png", dpi=150)
    plt.close(ax.figure)
    fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
    benchmark = monthly.loc[monthly.portfolio.str.startswith("CSI300") & monthly.gross_return.notna()].sort_values("label_end_date")
    for key, frame in pd.concat([d10.loc[d10.model_id.eq("OLS") & d10.feature_set.eq("F1")], monthly.loc[monthly.portfolio.eq("1/N")]]).groupby(["portfolio", "weight_method"]):
        ax.plot(frame.label_end_date, frame.gross_return, label=" / ".join(key), linewidth=.8)
    if not benchmark.empty:
        ax.plot(benchmark.label_end_date, benchmark.gross_return, label=benchmark.portfolio.iloc[0], linewidth=.9, alpha=.7)
    ax.set(title="OLS / F1 and benchmarks | observed gross monthly returns", ylabel="Monthly return")
    ax.legend(frameon=False)
    fig.savefig(figures / "baseline_monthly_returns.png", dpi=150)
    plt.close(fig)
    # 指数净值单独展示，只有指数端点齐全时才画连续曲线。
    if len(benchmark) == monthly.label_month.nunique():
        month_codes = pd.PeriodIndex(benchmark.label_month, freq="M").asi8
        if np.all(np.diff(month_codes) == 1):
            nav = pd.concat([pd.Series([1.], index=[benchmark.signal_date.iloc[0]]),
                             pd.Series((1 + benchmark.gross_return).cumprod().to_numpy(), index=benchmark.label_end_date)])
            fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
            ax.plot(nav.index, nav, color="#176987", label=benchmark.portfolio.iloc[0])
            ax.set(title="CSI 300 benchmark | observed close-to-close NAV", ylabel="NAV, initial = 1")
            ax.legend(frameon=False)
            fig.savefig(figures / "csi300_benchmark_nav.png", dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--benchmark-csv", type=Path, help="已核验来源的本地指数 CSV，列为 trade_date,close")
    parser.add_argument("--benchmark-kind", choices=("total_return", "price"))
    args = parser.parse_args()
    if (args.benchmark_csv is None) != (args.benchmark_kind is None):
        parser.error("指数文件和指数口径必须成对指定")
    run(ROOT / ("outputs/task10_smoke" if args.smoke else "outputs/portfolio"), args.smoke, args.benchmark_csv, args.benchmark_kind)
