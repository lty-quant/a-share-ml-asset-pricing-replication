"""Task 03A：只读核验已留存的 V1 输入，不生成训练数据。"""

from datetime import datetime, timezone
from hashlib import file_digest
from itertools import islice
from pathlib import Path
import os
import re

import numpy as np
from openpyxl import load_workbook
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
AUDIT = ROOT / "outputs/data_audit"
SAMPLE_RUN = os.environ.get("PAPER_REPLICATION_SAMPLE_RUN", "sample_run")
SAMPLES = DATA / "external" / "samples" / SAMPLE_RUN
PRICE = DATA / "daily_adj_close_post_20260630.pkl"
FACTORS = DATA / "descriptors.pkl"
FIRST_MONTH, LAST_MONTH = "2002-01", "2026-05"
F1 = "mktcap book_value_to_total_mktcap_mrq momentum_21".split()
F2_EXTRA = (
    "net_profit_to_total_mktcap_ttm dividendyield2 momentum_academic_252_21 long_term_reversal_756 "
    "total_vol_21 total_vol_63 idios_vol_capm_252 market_beta_252 net_profit_to_book_value_ttm "
    "return_on_invested_capital_ttm asset_growth_mrq"
).split()
F3_EXTRA = "illiq_252 turnover_252 amount_21 abnormal_turnover_21 liquidity_shock_21_252 zero_return_ratio_252".split()
FINANCIAL = set((
    "book_value_to_total_mktcap_mrq net_profit_to_total_mktcap_ttm dividendyield2 "
    "net_profit_to_book_value_ttm return_on_invested_capital_ttm asset_growth_mrq"
).split())
CODE = re.compile(r"[0-9]{6}\.(SH|SZ|BJ)")


def fingerprint(path):
    metadata = path.stat()
    with path.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    return (metadata.st_size, metadata.st_mtime_ns, digest)


def date_checks(dates):
    dates = pd.DatetimeIndex(dates)
    unique = dates.dropna().unique().sort_values()
    monthly = pd.Series(unique.to_period("M")).value_counts()
    return {
        "start": str(unique.min().date()) if len(unique) else "",
        "end": str(unique.max().date()) if len(unique) else "",
        "dates": len(unique),
        "observed_months": len(monthly),
        "max_dates_per_month": int(monthly.max()) if len(monthly) else 0,
        "invalid_dates": int(dates.isna().sum()),
    }


def codes_summary(codes):
    keys = pd.Index(codes).unique()
    unknown = [str(code) for code in keys if not CODE.fullmatch(str(code))]
    sh_sz = sum(str(code).endswith((".SH", ".SZ")) and CODE.fullmatch(str(code)) is not None for code in keys)
    return {"distinct_codes": len(keys), "format": "6 digits + .SH/.SZ/.BJ",
            "valid_sh_sz_format": sh_sz, "unmatched_format": len(unknown),
            "unmatched_format_examples": "|".join(unknown[:5])}


def numeric_checks(values):
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    finite = numeric[np.isfinite(numeric)]
    result = {
        "non_null": int(values.notna().sum()),
        "finite": len(finite),
        "finite_fraction_of_stored": len(finite) / len(values) if len(values) else None,
        "non_null_invalid": int(values.notna().sum()) - len(finite),
        "zeros": int((finite == 0).sum()),
        "negative": int((finite < 0).sum()),
    }
    if len(finite):
        result.update(zip(("min", "p01", "median", "p99", "max"),
                          np.quantile(finite, [0, 0.01, 0.5, 0.99, 1])))
    return result


def audit_factors():
    # 一次加载因子字典。逐字段核对已批准候选，原容器与其他字段不拼接。
    factors = pd.read_pickle(FACTORS)
    catalog = []
    for name, values in factors.items():
        catalog.append({
            "category": "factor_key", "path": FACTORS.relative_to(ROOT).as_posix(),
            "item": str(name), "container": type(factors).__name__, "object_type": type(values).__name__,
            "shape": str(getattr(values, "shape", "")), "dtype": str(getattr(values, "dtype", "")),
            "index_names": "|".join(str(k) for k in values.index.names) if hasattr(values, "index") else "",
        })
    rows = []
    for group, names in (("F1", F1), ("F2_extra", F2_EXTRA), ("F3_extra", F3_EXTRA)):
        for name in names:
            values = factors.get(name)
            row = {"feature": name, "set": group, "exists": values is not None}
            if values is None:
                row.update(status="BLOCKED" if group == "F1" else "EXCLUDED",
                           evidence="原始因子键不存在，未映射其他字段",
                           unit_evidence="无", pit_evidence="无")
            else:
                assert isinstance(values, pd.Series) and list(values.index.names) == ["date", "asset"], name
                dates = values.index.get_level_values("date")
                within = (dates >= pd.Timestamp("2002-01-01")) & (dates < pd.Timestamp("2026-06-01"))
                row.update(date_checks(dates), **codes_summary(values.index.get_level_values("asset")),
                           dtype=str(values.dtype), stored=len(values), duplicate_index=int(values.index.duplicated().sum()),
                           candidate_window_rows=int(within.sum()),
                           **numeric_checks(values))
                row["frequency"] = "observed one date per month" if row["max_dates_per_month"] == 1 else "multiple dates/month"
                row["unit_evidence"] = "字段名仅供推断，未证实单位"
                row["pit_evidence"] = ("用户说明实际公告日对齐，原始公告时间、财报版本和市值分母未可重验"
                                       if name in FINANCIAL else "可观察索引日期；形成、滚动窗口与可得时间未获来源证明")
                row.update(status="PENDING_ADMISSION", evidence="结构与数值审计；准入见 feature_admission.csv")
                if name == "mktcap":
                    row["unit_evidence"] = "本轮复核与 total_mv 的倍率；元/万元仍为有依据的解释"
                if name == "zero_return_ratio_252":
                    row["evidence"] += "；零收益比例不能视为零成交"
            rows.append(row)

    cap, mv = factors["mktcap"], factors["total_mv"]
    pair = pd.concat([cap.rename("cap"), mv.rename("mv")], axis=1, join="inner").dropna()
    implied_cap = pair["mv"].to_numpy() * 10000
    actual_cap = pair["cap"].to_numpy()
    comparison = {
        "category": "market_cap_cross_check", "item": "mktcap_vs_total_mv", "rows": len(pair),
        "exact_equal": int((actual_cap == implied_cap).sum()),
        "equal_rtol_1e_12": int(np.isclose(actual_cap, implied_cap, rtol=1e-12, atol=0).sum()),
        "max_abs_error": float(np.max(np.abs(actual_cap - implied_cap))),
        "notes": "对齐共同非空索引；倍率为内部关系，不证明口径/可得时间。",
    }
    # 保留三只股票的历史动量切片用于日期及收益单位的交叉核对。
    stocks = ("000001.SZ", "000002.SZ", "600000.SH")
    momentum = factors.get("momentum_21")
    sample = {} if momentum is None else {
        stock: momentum.xs(stock, level="asset").copy()
        for stock in stocks if stock in momentum.index.levels[1]
    }
    return catalog, rows, comparison, sample


def read_samples(api):
    paths = sorted(SAMPLES.glob(f"{api}_*.csv"))
    if api == "daily":
        paths = [path for path in paths if not path.name.startswith("daily_basic_")]
    return pd.concat([pd.read_csv(path, dtype={"trade_date": str, "cal_date": str, "ts_code": str})
                      for path in paths], ignore_index=True)


def audit_prices(momentum):
    # 价格表单独读入，先做域/索引核验，再与已缓存少量 Tushare 数据对齐。
    price = pd.read_pickle(PRICE)
    assert isinstance(price, pd.DataFrame) and isinstance(price.index, pd.DatetimeIndex)
    assert not price.index.has_duplicates and not price.columns.has_duplicates
    assert price.index.is_monotonic_increasing
    dates = price.index
    array = price.to_numpy(copy=False)
    finite_count = 0
    nonpositive = 0
    nonfinite_nonmissing = 0
    for block in np.array_split(array, 32, axis=0):
        finite = np.isfinite(block)
        finite_count += int(finite.sum())
        nonpositive += int((finite & (block <= 0)).sum())
        nonfinite_nonmissing += int(np.isinf(block).sum())
    audit = [{
        "category": "price", "item": PRICE.name, **date_checks(dates), **codes_summary(price.columns),
        "rows": len(price), "columns": price.shape[1], "index_name": str(price.index.name),
        "column_axis_name": str(price.columns.name), "dtype": str(array.dtype), "valid_numeric_cells": finite_count,
        "nonpositive": nonpositive, "infinite": nonfinite_nonmissing,
        "missing_cells": int(array.size - finite_count - nonfinite_nonmissing),
        "notes": "价格日期仅为观察日，须与交易日历比对；代码形态不等于证券类别。",
    }]
    daily, basic, adj = (read_samples(api) for api in ("daily", "daily_basic", "adj_factor"))
    keys = ["ts_code", "trade_date"]
    paired = daily.merge(adj, on=keys, validate="one_to_one").sort_values(keys)
    for stock, group in paired.groupby("ts_code"):
        quote_dates = pd.to_datetime(group["trade_date"], format="%Y%m%d")
        local = price[stock].reindex(quote_dates).to_numpy()
        returned = group["close"].to_numpy() * group["adj_factor"].to_numpy()
        valid = np.isfinite(local) & np.isfinite(returned) & (local > 0) & (returned > 0)
        ratios = local[valid] / returned[valid]
        audit.append({"category": "adjustment_ratio", "item": stock, "rows": len(ratios),
                      "min": ratios.min(), "max": ratios.max(),
                      "max_relative_deviation_from_median": np.max(np.abs(ratios / np.median(ratios) - 1)),
                      "notes": "共同日后复权比例；近常数并不证明分红、送转、退市事件规则。"})
        for day, raw_price, implied_value in zip(quote_dates, local, returned):
            audit.append({"category": "adjustment_sample", "item": stock, "date": day.date(),
                          "local_price": raw_price, "external_close_times_factor": implied_value,
                          "ratio": raw_price / implied_value if np.isfinite(raw_price) and implied_value > 0 else None})

    for api, day in retained_gaps(daily, basic, adj):
        point = pd.Timestamp(day)
        audit.append({"category": "retained_02a_gap", "item": api, "date": point.date(),
                      "local_price": price.loc[point, "000001.SZ"] if point in dates else None,
                      "notes": "000001.SZ 留存复权因子有值，但该接口未见同日记录；不由缺行本身判断原因。"})

    for stock, values in momentum.items():
        # 锚点比较使用直接两点取值，不对停牌空值作前填或应用到模型。
        quote = price[stock]
        month_end_dates = dates.to_series().groupby(dates.to_period("M")).max()
        candidates = (("21_observed_sessions", quote / quote.shift(21) - 1),
                      ("previous_observed_month_end", quote.reindex(pd.DatetimeIndex(month_end_dates)).pct_change(fill_method=None)))
        for name, reconstructed in candidates:
            check = pd.concat([values, reconstructed], axis=1, join="inner").dropna().to_numpy(float)
            if len(check) == 0:
                audit.append({"category": "momentum_diagnostic", "item": f"{stock}:{name}", "rows": 0})
                continue
            errors = np.abs(check[:, 0] - check[:, 1])
            audit.append({"category": "momentum_diagnostic", "item": f"{stock}:{name}", "rows": len(check),
                          "equals_atol_1e_6": int((errors <= 1e-6).sum()), "median_abs_difference": np.median(errors),
                          "notes": "与本地收盘收益的同索引诊断；不是供应商原算法或可得时点证明。"})
    return audit, dates


def retained_gaps(daily, basic, adj):
    stock = "000001.SZ"
    factor_days = set(adj.loc[adj["ts_code"].eq(stock) & adj["trade_date"].str.startswith("201201"), "trade_date"])
    for api, sample in (("daily", daily), ("daily_basic", basic)):
        quote_days = set(sample.loc[sample["ts_code"].eq(stock), "trade_date"])
        for day in sorted(factor_days - quote_days):
            yield api, day


def read_rf_workbook(path):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = book["sheet1"]
        # 文件维度元数据声明只有 1 列，而物理行有 4 列。重置读视图，不修改原件。
        sheet.reset_dimensions()
        rows = sheet.values
        header, labels, units = list(islice(rows, 3))
        if tuple(header) != ("Trddt", "Cvtype", "Yeartomatu", "Yield") or "收益率(%)" not in labels:
            raise ValueError("中债工作簿表头与协议不一致")
        return pd.DataFrame(list(rows), columns=header), str(labels), str(units)
    finally:
        book.close()


def rf_date_before(sessions, anchor, yields):
    # 只能使用信号日之前最近 5 个交易日，不包含信号日或非交易日。
    end = sessions.searchsorted(anchor, side="left")
    allowed = sessions[max(end - 5, 0):end]
    known = yields.reindex(allowed).dropna()
    return (None, None) if known.empty else (known.index[-1], known.iloc[-1])


def audit_rf(path, observed_dates):
    raw, labels, units = read_rf_workbook(path)
    dates = pd.to_datetime(raw["Trddt"], errors="coerce")
    tenor = pd.to_numeric(raw["Yeartomatu"], errors="coerce")
    typ = pd.to_numeric(raw["Cvtype"], errors="coerce")
    value = pd.to_numeric(raw["Yield"], errors="coerce")
    selected = typ.eq(1) & tenor.eq(1)
    finite = np.isfinite(value)
    valid = selected & dates.notna() & finite
    duplicate = dates[valid].duplicated(keep=False)
    eligible = pd.Series(value[valid].to_numpy(), index=dates[valid]).sort_index()
    quote = eligible[~eligible.index.duplicated(keep=False)]
    change = quote.diff()  # Yield 以百分数计，0.5 个百分点对应 50bp。
    flags = change.abs().gt(0.5)
    rf = [{"category": "rf", "item": "sheet1", "rows": len(raw), **date_checks(dates[valid]),
           "selected_rows": int(selected.sum()), "other_rows": int((~selected).sum()),
           "invalid_selected": int((selected & ~valid).sum()), "min": quote.min(), "max": quote.max(),
           "duplicate_date_rows": int(duplicate.sum()), "year_2001_rows": int((dates[valid].dt.year == 2001).sum()),
           "weekend_rows": int((dates[valid].dt.dayofweek >= 5).sum()), "flagged_changes_gt_50bp": int(flags.sum()),
           "notes": f"{labels} / {units}；单位按 Yield 字段说明为百分数。50bp 是诊断阈值，未清洗。"}]
    for day in quote.index[flags]:
        rf.append({"category": "rf_jump_flag", "item": "raw_yield_unchanged", "date": day.date(),
                   "raw_yield_percent": quote[day], "change_bps": change[day] * 100})

    official = read_samples("trade_cal")
    official["date"] = pd.to_datetime(official["cal_date"], format="%Y%m%d")
    official["open"] = pd.to_numeric(official["is_open"]).eq(1)
    anchors = observed_dates.to_series().groupby(observed_dates.to_period("M")).max()
    for month in pd.period_range(FIRST_MONTH, LAST_MONTH, freq="M"):
        anchor = anchors.get(month)
        known_month = official.loc[official["date"].dt.to_period("M") == month]
        if len(known_month) == month.days_in_month:
            official_days = pd.DatetimeIndex(official.loc[official["open"], "date"]).unique().sort_values()
            anchor = known_month.loc[known_month["open"], "date"].max()
            previous = official_days[official_days < anchor]
            verified = len(previous) >= 5 and month.start_time <= previous[-5]
        else:
            verified = False
        sessions = official_days if verified else observed_dates
        rf_day, rf_value = (None, None) if anchor is None or pd.isna(anchor) else rf_date_before(sessions, anchor, quote)
        rf.append({"category": "rf_monthly_endpoint_diagnostic", "item": str(month),
                   "signal_day": anchor.date() if anchor is not None and not pd.isna(anchor) else "",
                   "source_date": rf_day.date() if rf_day is not None else "",
                   "raw_yield_percent": rf_value, "calendar_source": "02A SSE" if verified else "observed_price_dates",
                   "notes": "覆盖诊断；晚于信号日不取，不采用周末日历之外的记录；发布时间未独立验证。"})
    return rf


def main():
    rf_path, = DATA.glob("中债国债收益率情况表*/BND_TreasYield.xlsx")
    source_paths = [
        PRICE, FACTORS, rf_path, rf_path.with_name("BND_TreasYield[DES][xlsx].txt"),
        rf_path.with_name("版权声明.pdf"),
        AUDIT / "source_availability.csv", AUDIT / "data_gap_report.md",
        *sorted(SAMPLES.glob("*.csv")),
    ]
    before = {path: fingerprint(path) for path in source_paths}
    print(f"Input hashes: {len(before)} paths", flush=True)
    catalog, feature_rows, cap, momentum = audit_factors()
    print(f"Factor keys: {len(catalog)}; candidate fields: {len(feature_rows)}", flush=True)
    price_rows, observed_dates = audit_prices(momentum)
    rf_rows = audit_rf(rf_path, observed_dates)
    inventory = []
    for path, (size, modified, digest) in before.items():
        unchanged = fingerprint(path) == (size, modified, digest)
        inventory.append({
            "category": "file", "path": path.relative_to(ROOT).as_posix(),
            "format": path.suffix.lower(), "bytes": size,
            "mtime_utc": datetime.fromtimestamp(modified / 1e9, tz=timezone.utc).isoformat(),
            "mtime_ns": modified, "sha256": digest, "unchanged": unchanged,
        })
    if not all(row["unchanged"] for row in inventory):
        raise RuntimeError("审计输入在读取期间变化")
    inventory.extend(catalog)
    pd.DataFrame(inventory).to_csv(AUDIT / "data_inventory.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(feature_rows).to_csv(AUDIT / "selected_feature_audit.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([cap, *price_rows, *rf_rows]).to_csv(AUDIT / "price_and_rf_audit.csv", index=False, encoding="utf-8-sig")
    print(f"Completed local audit, unchanged inputs: {len(before)}", flush=True)


if __name__ == "__main__":
    main()
