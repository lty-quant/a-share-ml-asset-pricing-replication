"""Task 03A 方案 B：复用统计，执行分期抽样和可追溯准入。"""

from decimal import Decimal
import json

import numpy as np
import pandas as pd

from .audit_existing_data import (
    AUDIT, CODE, FACTORS, FINANCIAL, FIRST_MONTH, LAST_MONTH, PRICE, ROOT,
    fingerprint, read_samples, retained_gaps,
)


SEED = 42
CHECK_WINDOWS = (("2002-01", "2009-12"), ("2010-01", "2018-12"), ("2019-01", "2026-05"))
CONCEPTS = {
    "mktcap": ("规模；参照 mve", "与 total_mv 的 10,000 倍实测关系；元/万元仍是来源解释"),
    "book_value_to_total_mktcap_mrq": ("账面权益/市值；参照 bm", "原始分子口径、分母日期与时点待核"),
    "momentum_21": ("短期动量；参照 mom1m", "三股的 21 观察日简单收益比自然月收益更接近本地字段"),
    "net_profit_to_total_mktcap_ttm": ("盈利相对于市值", "TTM 利润类型及比例量纲未证实"),
    "dividendyield2": ("股息率水平；参照 dy", "比例或百分数、股息时点与分母未证实"),
    "momentum_academic_252_21": ("跳过近期的长期动量；参照 mom12m", "毛比率候选，252/21 交易日与自然月定义不同"),
    "long_term_reversal_756": ("长期反转候选；参照 mom36m", "正值不能区分毛累计收益、回看和反转方向"),
    "total_vol_21": ("短期总波动；参照 volatility", "是否年化及收益单位未证实"),
    "total_vol_63": ("中期总波动", "窗口形式与年化未证实"),
    "idios_vol_capm_252": ("特异波动代理；参照 idiovol", "基准、回归取样和年化未证实"),
    "market_beta_252": ("市场暴露代理；参照 beta", "基准和最短有效窗口未证实"),
    "net_profit_to_book_value_ttm": ("净资产收益率；参照 roeq", "TTM 分子及账面权益版本未证实"),
    "return_on_invested_capital_ttm": ("投入资本回报；参照 roic", "资本分母、利润调整及单位未证实"),
    "asset_growth_mrq": ("资产增长；参照 agr", "季度同比或环比未知，与原文年度变量不同"),
    "illiq_252": ("非流动性代理；参照 ill", "单位、零成交处理和实际窗口未知，不能视为原文单月构造"),
    "turnover_252": ("换手强度代理；参照 turn", "百分数、股数分母和聚合方式均未知"),
    "amount_21": ("成交金额水平代理；参照 dolvol", "金额单位和聚合方式未知，不使用为金额波动率"),
    "abnormal_turnover_21": ("异常换手代理；参照 atr", "原文事件回归和残差聚合未核实"),
    "liquidity_shock_21_252": ("短长窗流动性冲击代理", "窗口及比率/差值未知，无原文精确对应"),
    "zero_return_ratio_252": ("零收益比例代理", "有界比例，区别于原文零成交指标 zerotrade"),
}
NONNEGATIVE = set(
    "mktcap dividendyield2 total_vol_21 total_vol_63 idios_vol_capm_252 illiq_252 turnover_252 amount_21".split()
)


def evidence_status(group, problem, observed):
    if problem or not observed:
        return "BLOCKED" if group == "F1" else "EXCLUDED"
    return "CONDITIONAL"


def sample_by_period(values, rng):
    """三个固定时期各抽四个证券月份；每一时期尽量覆盖两个交易所。"""
    dates = values.index.get_level_values("date")
    codes = values.index.get_level_values("asset")
    months = dates.to_period("M")
    valid_codes = np.asarray(codes.str.fullmatch(CODE, na=False), dtype=bool)
    for start, end in CHECK_WINDOWS:
        mask = (months >= start) & (months <= end) & valid_codes & values.notna().to_numpy()
        for exchange in (".SH", ".SZ"):
            indices = np.flatnonzero(mask & np.asarray(codes.str.endswith(exchange, na=False), dtype=bool))
            if len(indices):
                for position in rng.choice(indices, size=min(2, len(indices)), replace=False):
                    yield dates[position], codes[position], float(values.iloc[position])


def data_versions():
    inventory = pd.read_csv(AUDIT / "data_inventory.csv", dtype=str)
    declared = inventory[inventory["category"].eq("file")]
    versions = {}
    for row in declared.itertuples():
        path = ROOT / row.path
        version = fingerprint(path)
        # 旧清单的纳秒列曾以浮点数序列化。以字节及 SHA-256 确认复用版本。
        if version[0] != int(Decimal(row.bytes)) or version[2] != row.sha256 or path in versions:
            raise ValueError("复用的审计输入和原清单不一致")
        versions[path] = version
    if len(versions) != 32:
        raise ValueError("复用的 03A 清单不含预期的 32 个输入")
    return versions


def main():
    versions = data_versions()
    basic_stats = pd.read_csv(AUDIT / "selected_feature_audit.csv").set_index("feature")
    rng = np.random.default_rng(SEED)
    data = pd.read_pickle(FACTORS)
    samples, latest_observation = {}, {}
    for name in CONCEPTS:
        values = data.get(name)
        if values is not None:
            samples[name] = list(sample_by_period(values, rng))
            dates = values.index.get_level_values("date").unique().sort_values()
            latest_observation[name] = pd.Series(dates, index=dates.to_period("M"))
    del values, data
    price = pd.read_pickle(PRICE)
    observed_close = price.index.to_series().groupby(price.index.to_period("M")).max()
    cal = read_samples("trade_cal")
    open_sse = pd.to_datetime(cal.loc[cal["is_open"].eq(1), "cal_date"], format="%Y%m%d")
    official_may_end = open_sse.loc[open_sse.dt.to_period("M").eq("2026-05")].max()
    rows = []
    for name, (concept, unit_note) in CONCEPTS.items():
        stat = basic_stats.loc[name]
        sample = samples.get(name, [])
        dates = latest_observation.get(name, pd.Series(index=pd.PeriodIndex([], freq="M"), dtype="datetime64[ns]"))
        sample_issues = []
        if not stat["exists"] or stat["duplicate_index"] or stat["invalid_dates"] or stat["max_dates_per_month"] != 1:
            sample_issues.append("字段存在性或索引检查失败")
        if name in NONNEGATIVE and (stat["min"] < 0 or (name == "mktcap" and stat["min"] == 0)):
            sample_issues.append("与经济值域矛盾")
        if name == "zero_return_ratio_252" and not (0 <= stat["min"] <= stat["max"] <= 1):
            sample_issues.append("比例超出 [0,1]")
        if name == "long_term_reversal_756":
            sample_issues.append("无法判断反转方向或排除最近窗口，保留为未准入候选")
        if pd.notna(official_may_end) and dates.get(pd.Period("2026-05"), official_may_end) > official_may_end:
            sample_issues.append("2026-05 因子观察日晚于已核验月末")
        diagnostic_months = dates.loc[FIRST_MONTH:LAST_MONTH]
        future_vs_observed = int(diagnostic_months.gt(observed_close.reindex(diagnostic_months.index)).sum())
        status = evidence_status(stat["set"], sample_issues, len(sample) == 12)
        price_available = sum(day in price.index and asset in price.columns and
                              pd.notna(price.at[day, asset]) for day, asset, _ in sample)
        rows.append({
            "feature": name, "set": stat["set"], "status": status, "economic_proxy": concept,
            "verified_attributes": "既有结构/数值统计及三期原值抽样；未认证全期 PIT",
            "unit_or_window_evidence": unit_note, "sample_seed": SEED, "sample_size": len(sample),
            "source_assumption": ("老师提供已处理，用户转述按实际公告日对齐；财报版本和公告时刻未独立验证"
                                  if name in FINANCIAL else "老师提供已处理；已存日期暂作形成日期，时分与修订未知"),
            "pit_condition": "仅在 04 独立确认信号月末且因子日不晚于截止时可使用；不补造可得时刻",
            "official_2026_05_end": official_may_end.date(), "later_than_observed_month_end_count": future_vs_observed,
            "same_day_local_prices_available_in_sample": price_available,
            "date_start": stat["start"], "date_end": stat["end"], "frequency": stat["frequency"],
            "finite_fraction_of_stored": stat["finite_fraction_of_stored"],
            "observed_min": stat["min"], "observed_max": stat["max"],
            "decision_basis": "；".join(sample_issues) or "按 C1 方案 B 的概念代理有条件准入",
            "sample_dates_codes_values": json.dumps([(day.date().isoformat(), asset, value)
                                                     for day, asset, value in sample]),
        })

    # 原价外部验证不足时，只量化已知事件窗口，不将相同价错误解释为真实成交。
    bank = price["000001.SZ"]
    for start, end in (("2009-12-24", "2009-12-29"), ("2012-01-09", "2012-01-13"),
                       ("2024-06-12", "2024-06-17")):
        window = bank.loc[start:end]
        print(f"000001.SZ {start}..{end}: {[(d.date().isoformat(), float(v)) for d, v in window.items()]}")
    print("cash_dividend_adj_return_20240614", bank.at[pd.Timestamp("2024-06-14")] / bank.at[pd.Timestamp("2024-06-13")] - 1)
    del price
    gaps = list(retained_gaps(*(read_samples(api) for api in ("daily", "daily_basic", "adj_factor"))))
    print("retained_gaps", gaps)
    if any(fingerprint(path) != version for path, version in versions.items()):
        raise RuntimeError("只读核验期间输入发生变化")
    result = pd.DataFrame(rows)
    result.to_csv(AUDIT / "feature_admission.csv", index=False, encoding="utf-8-sig")
    print(result.groupby(["set", "status"]).size().to_string())
    print("unchanged inputs", len(versions))
    if result["status"].eq("BLOCKED").any() or not (result["set"].eq("F3_extra") & result["status"].eq("CONDITIONAL")).any():
        raise SystemExit(2)


if __name__ == "__main__":
    main()
