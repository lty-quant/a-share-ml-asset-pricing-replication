"""Task 06: 以冻结资格池构造月度特征及含红利再投资的超额收益。"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from .audit_existing_data import DATA, PRICE, ROOT, fingerprint, read_rf_workbook, rf_date_before
from .reconcile_csmar_history import OUT, VERSION, calendar_inputs, write_csv
from .reconstruct_csmar_month_ends import exchange_resume_evidence


KEY = ["asset", "prediction_month"]
MARKET = {"1": ".SH", "4": ".SZ", "16": ".SZ", "32": ".SH"}
SMOKE = ["2002-07", "2003-09", "2003-12", "2008-01", "2012-01", "2015-06", "2024-05", "2026-05"]
SEED = 42
VERSION_NAME = os.environ.get("PAPER_REPLICATION_DATA_VERSION", "dataset_version")


def labels_calendar(snapshot):
    sessions = calendar_inputs()
    monthly = pd.Series(sessions).groupby(sessions.strftime("%Y-%m")).max()
    path, = DATA.glob("中债国债收益率情况表*/BND_TreasYield.xlsx")
    version = fingerprint(path)
    original, _, _ = read_rf_workbook(path)
    if fingerprint(path) != version:
        raise ValueError("读取期间 RF 原始文件已变化")
    curve = original.loc[pd.to_numeric(original.Cvtype).eq(1) & pd.to_numeric(original.Yeartomatu).eq(1)]
    yields = pd.Series(pd.to_numeric(curve.Yield, errors="raise").to_numpy(), index=pd.to_datetime(curve.Trddt)).sort_index()
    if yields.index.hasnans or not yields.index.is_unique or not np.isfinite(yields).all() or yields.le(-100).any():
        raise ValueError("中债一年期曲线的日期、唯一性或利率不符合 B2")
    dates = snapshot[["prediction_month", "signal_date"]].drop_duplicates().sort_values("prediction_month").copy()
    dates["label_month"] = (pd.PeriodIndex(dates.prediction_month, freq="M") + 1).astype(str)
    dates["label_end_date"] = dates.label_month.map(monthly)
    if not dates.prediction_month.is_unique or not dates.signal_date.eq(dates.prediction_month.map(monthly)).all():
        raise ValueError("信号日与沪深日历端点冲突")
    rf = [rf_date_before(sessions, day, yields) for day in dates.signal_date]
    dates[["rf_quote_date", "rf_yield_percent"]] = pd.DataFrame(rf, index=dates.index)
    old = pd.read_csv(ROOT / f"outputs/data_audit/calendar_rf_coverage_{VERSION}.csv", parse_dates=["rf_record_date"])
    check = dates.merge(old[["prediction_month", "rf_record_date", "yield_percent"]], on="prediction_month", validate="one_to_one")
    if len(check) != len(dates) or not check.rf_quote_date.eq(check.rf_record_date).all() or not np.allclose(check.rf_yield_percent, check.yield_percent, rtol=0, atol=1e-12):
        raise ValueError("RF 重算与验收端点不符")
    # 年化百分数换成当月的简单收益；另保存已预设的简单除 12 口径。
    dates["rf_return"] = np.expm1(np.log1p(dates.rf_yield_percent / 100) / 12)
    dates["rf_sensitivity_div12"] = dates.rf_yield_percent / 1200
    dates["early_rf_period"] = dates.signal_date.dt.year.le(2004)
    if not (dates.rf_quote_date.lt(dates.signal_date) & dates.label_end_date.gt(dates.signal_date)).all():
        raise ValueError("无法可靠复算 RF 或标签端点")
    return dates, path.relative_to(ROOT).as_posix(), version[2]


def price_and_status(run, dates):
    days = set(pd.concat([dates.signal_date, dates.label_end_date]).dt.strftime("%Y-%m-%d"))
    realized = set(dates.label_month)
    endpoints, monthly, halt = [], [], []
    root = OUT / run
    for year in sorted({day[:4] for day in days}):
        path = root / "daily" / f"year={year}" / "daily.parquet"
        cols = ["Stkcd", "Trddt", "Markettype", "Adjprcwd", "Clsprc", "Dretwd", "Dnshrtrd", "source_file", "source_row"]
        prices = pd.read_parquet(path, columns=cols)
        prices = prices.loc[prices.Markettype.isin(MARKET)].copy()
        prices["asset"] = prices.Stkcd + prices.Markettype.map(MARKET)
        prices["label_month"] = prices.Trddt.str[:7]
        on_month = prices.loc[prices.label_month.isin(realized), ["asset", "label_month", "Dretwd"]].copy()
        r = pd.to_numeric(on_month.Dretwd, errors="coerce")
        on_month["log_return"] = np.log1p(r.where(r.gt(-1) & np.isfinite(r)))
        grouped = on_month.groupby(["asset", "label_month"], sort=False).log_return
        agg = grouped.agg(["size", "count", "sum"]).reset_index()
        agg["compound_dretwd"] = np.expm1(agg.pop("sum").where(agg["size"].eq(agg["count"])))
        monthly.append(agg.drop(columns="count").rename(columns={"size": "daily_return_rows"}))
        endpoints.append(prices.loc[prices.Trddt.isin(days)].drop(columns=["Stkcd", "Dretwd", "label_month"]))
        path = root / "suspension" / f"year={year}" / "suspension.parquet"
        if path.exists():
            h = pd.read_parquet(path, columns=["Stkcd", "Suspdate", "MarketType", "AllDay", "source_file"]).rename(
                columns={"Suspdate": "Trddt", "MarketType": "Markettype", "source_file": "halt_source_file"})
            halt.append(h.loc[h.Trddt.isin(days) & h.Markettype.isin(MARKET)])
    px = pd.concat(endpoints, ignore_index=True)
    px["date"] = pd.to_datetime(px.Trddt)
    px.drop(columns="Trddt", inplace=True)
    for column in ["Adjprcwd", "Clsprc", "Dnshrtrd"]:
        px[column] = pd.to_numeric(px[column], errors="coerce")
    status = pd.concat(halt, ignore_index=True) if halt else pd.DataFrame(columns=["Stkcd", "Trddt", "Markettype", "AllDay", "halt_source_file"])
    status = status.merge(exchange_resume_evidence(), on=["Stkcd", "Trddt", "Markettype"], how="left", validate="one_to_one")
    status["asset"] = status.Stkcd + status.Markettype.map(MARKET)
    status["date"] = pd.to_datetime(status.Trddt)
    status = status[["asset", "date", "AllDay", "resume_time", "halt_source_file"]]
    return px, status, pd.concat(monthly, ignore_index=True)


def assign_return(frame):
    # 缺失原因优先级固定。退市、停牌、源值、链路各自的原始证据列仍可交叉统计。
    positive = lambda col: frame[col].gt(0).fillna(False) & np.isfinite(frame[col].fillna(np.nan))
    s_traded, e_traded = positive("start_Dnshrtrd"), positive("end_Dnshrtrd")
    s_halt, e_halt = frame.start_AllDay.eq("Y"), frame.end_AllDay.eq("Y")
    s_partial = frame.start_AllDay.eq("N") & frame.start_resume_time.isna()
    e_partial = frame.end_AllDay.eq("N") & frame.end_resume_time.isna()
    d = frame.delist_date.gt(frame.signal_date) & frame.delist_date.le(frame.label_end_date)
    still_pending = ~positive("start_Adjprcwd") | ~positive("end_Adjprcwd")
    raw_return = frame.end_Adjprcwd.div(frame.start_Adjprcwd).sub(1)
    chain_ok = np.isclose(raw_return, frame.compound_dretwd, atol=0.0001, rtol=0.0001, equal_nan=False)
    checks = [d, (s_halt & s_traded) | (e_halt & e_traded), s_halt | e_halt, s_partial | e_partial,
              still_pending, ~s_traded | ~e_traded, ~chain_ok, frame.rf_return.isna()]
    values = ["DELISTING_RECOVERY_UNVERIFIED", "HALT_VOLUME_CONFLICT", "FULL_DAY_VALUATION_UNVERIFIED", "PARTIAL_HALT_CLOSE_UNVERIFIED",
              "MISSING_OR_INVALID_CSMAR_PRICE", "CLOSE_TRADE_UNVERIFIED", "ADJUSTMENT_CHAIN_UNVERIFIED", "RF_UNAVAILABLE"]
    reason = np.select([pd.Series(check).fillna(False).to_numpy(dtype=bool) for check in checks], values, default="")
    result = frame.assign(delist_in_horizon=d, chain_ok=chain_ok, label_missing_reason=reason, label_available=reason == "")
    result["total_return"] = raw_return.where(result.label_available)
    result["excess_return"] = result.total_return - result.rf_return
    result["label_available_date"] = result.label_end_date.where(result.label_available)
    return result


def build(smoke):
    panel = ROOT / "outputs/panel"
    info = json.loads((panel / "universe_metadata.json").read_text(encoding="utf-8"))
    source = panel / "eligible_factor_snapshot.parquet"
    snapshot = pd.read_parquet(source)
    if smoke:
        snapshot = snapshot.loc[snapshot.prediction_month.isin(SMOKE)].copy()
    lookup = pd.read_csv(panel / "factor_cutoff_checks.csv", parse_dates=["signal_date", "factor_source_date"])
    lookup = lookup.loc[lookup.prediction_month.isin(snapshot.prediction_month)]
    if set(lookup.feature) != set(info["features"]) or lookup.duplicated(["prediction_month", "feature"]).any() or not lookup.factor_source_date.eq(lookup.signal_date).all():
        raise ValueError("Task 04 准入快照需要确证且一致的来源日期")
    dates, rf_source, rf_sha = labels_calendar(snapshot)
    x = snapshot.merge(dates[["prediction_month", "label_month"]], on="prediction_month", validate="many_to_one")
    if len(x) != len(snapshot) or x.duplicated(KEY).any():
        raise ValueError("特征侧资格池键发生变化")
    names = {name: f"proxy_{name}" for name in info["features"]}
    x = x.rename(columns=names).assign(feature_asof_date=x.signal_date, source_version=VERSION_NAME)
    roster = pd.read_parquet(panel / "universe_monthly.parquet", columns=[*KEY, "delist_date", "eligible"])
    roster = roster.loc[roster.eligible & roster.prediction_month.isin(snapshot.prediction_month), [*KEY, "delist_date"]]
    y = x[[*KEY, "signal_date", "feature_asof_date", "source_version"]].merge(dates, on=["prediction_month", "signal_date"], validate="many_to_one")
    y = y.merge(roster, on=KEY, validate="one_to_one")
    prices, halt, chain = price_and_status(info["run"], dates)
    for prefix, date in [("start", "signal_date"), ("end", "label_end_date")]:
        for table in [prices, halt]:
            labels = {c: f"{prefix}_{c}" for c in table if c not in ["asset", "date"]}
            y = y.merge(table.rename(columns={"date": date, **labels}), on=["asset", date], how="left", validate="many_to_one")
    y = assign_return(y.merge(chain, on=["asset", "label_month"], how="left", validate="many_to_one"))
    if len(y) != len(x) or y.label_available_date.isna().eq(y.label_available).any():
        raise ValueError("标签侧没有保留完整事前预测池或日期无效")

    dest = ROOT / "outputs" / "task06_smoke" if smoke else ROOT / "outputs"
    for folder in ["features", "labels", "panel", "metadata"]:
        (dest / folder).mkdir(parents=True, exist_ok=True)
    focus = pd.concat([g.sample(n=min(12, len(g)), random_state=SEED) for _, g in y.groupby(pd.cut(y.label_end_date.dt.year, [2001, 2009, 2018, 2026]), observed=True)])
    teacher_version = fingerprint(PRICE)
    eda = json.loads((ROOT / "outputs/eda/eda_metadata.json").read_text(encoding="utf-8"))
    if teacher_version[2] != eda["price_sha256"]:
        raise ValueError("教师价格与独立验收版本不同")
    teacher = pd.read_pickle(PRICE)
    if fingerprint(PRICE) != teacher_version:
        raise ValueError("读取期间教师价格发生变化")
    comparison = teacher.reindex(pd.DatetimeIndex(pd.concat([y.signal_date, y.label_end_date]).unique()).sort_values()).stack()
    for name, date in [("teacher_start_price", "signal_date"), ("teacher_end_price", "label_end_date")]:
        index = pd.MultiIndex.from_frame(y[[date, "asset"]])
        y[name] = comparison.reindex(index).to_numpy()
    y["teacher_ratio_minus_one"] = y.teacher_end_price.div(y.teacher_start_price).sub(1)
    y["teacher_minus_total_return"] = y.teacher_ratio_minus_one - y.total_return
    focus = y.loc[focus.index]
    focus = focus.merge(x[[*KEY, names["mktcap"], names["momentum_21"]]], on=KEY, validate="one_to_one")
    write_csv(focus, dest / "labels/sample_crosscheck.csv")
    write_csv(y.groupby(["prediction_month", "label_missing_reason"], dropna=False).size().rename("rows").reset_index(), dest / "labels/label_coverage.csv")

    admission = pd.read_csv(ROOT / "outputs/data_audit/feature_admission.csv")
    admission["model_feature"] = admission.feature.map(names)
    admission["source_path"] = "data/descriptors.pkl"
    admission["source_sha256"] = info["factor_sha256"]
    admission["exact_formula"] = "供应商公式未经独立证实，窗口证据见 unit_or_window_evidence"
    admission["observation_period"] = "date/asset 已存月度截面和已验收交易日历相同"
    admission["available_at"] = "C1 已批准形成日期代理；逐笔公告、可得时分、版本未知"
    admission["missing_policy"] = "缺失保留；Task 07 在训练折估计跨期填补"
    write_csv(admission, dest / "metadata/feature_dictionary.csv")
    definitions = [
        ("total_return", "end Adjprcwd / start Adjprcwd - 1; two exact closes with vetted chain", f"CSMAR TRD_Dalyr / {info['run']}"),
        ("rf_return", "(1 + Yield/100)^(1/12) - 1; prior session, <= 5 sessions", rf_source),
        ("rf_sensitivity_div12", "Yield / 1200", rf_source),
        ("excess_return", "total_return - rf_return", "Derived from accepted total return and RF"),
        ("label_available_date", "End session date, comparable when strictly earlier than subsequent decision", "SSE / SZSE historical trade_cal"),
        ("label_missing_reason", "Priority: delist > conflict > full halt > partial halt > price > trade > chain > RF", "Daily observations and archived historical roster")]
    write_csv(pd.DataFrame(definitions, columns=["field", "definition", "source"]).assign(unit="简单收益为小数；日期/原因例外", frequency="月"), dest / "metadata/label_dictionary.csv")
    meta = dict(version=VERSION_NAME, run=info["run"], feature_snapshot_sha256=fingerprint(source)[2], factor_sha256=info["factor_sha256"],
                csmar_manifest_sha256=fingerprint(OUT / info["run"] / "file_manifest.csv")[2],
                rf_sha256=rf_sha, teacher_price_sha256=teacher_version[2], label_months=y.label_month.nunique(),
                observation_rows=len(y), label_rows=int(y.label_available.sum()), seed=SEED,
                feature_sets={g: [names[k] for k in info["features"] if (admission.loc[admission.feature.eq(k), "set"].iat[0] in groups)]
                              for g, groups in {"F1": ["F1"], "F2": ["F1", "F2_extra"], "F3": ["F1", "F2_extra", "F3_extra"]}.items()},
                reasons=y.label_missing_reason.value_counts().to_dict())
    if not y.groupby("prediction_month").label_available.any().all():
        raise ValueError("存在无可评价标签的完整月份")
    x.to_parquet(dest / "features/X_monthly.parquet", index=False)
    y.to_parquet(dest / "labels/y_monthly.parquet", index=False)
    x.merge(y[[*KEY, "label_end_date", "label_available_date", "label_available", "label_missing_reason", "total_return", "rf_return", "excess_return"]],
            on=KEY, validate="one_to_one").to_parquet(dest / "panel/model_panel.parquet", index=False)
    (dest / "metadata/task06.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    build(parser.parse_args().smoke)
