"""Task 04：根据 A1 连续区间构造资格面板，并核对已准入因子的形成日。"""

import argparse
import json

import numpy as np
import pandas as pd

from .audit_csmar_history import OUT, ROOT, fingerprint
from .audit_existing_data import FACTORS
from .reconcile_csmar_history import write_csv


def validate_factor_months(values, signal_dates, name):
    if not isinstance(values, pd.Series) or list(values.index.names) != ["date", "asset"] or not values.index.is_unique:
        raise ValueError(f"{name} 的因子索引不满足 03A 准入条件")
    dates = pd.DatetimeIndex(values.index.get_level_values("date").unique()).sort_values()
    if dates.hasnans or dates.tz is not None:
        raise ValueError(f"{name} 存在无效因子日期或未约定时区")
    terms = pd.DataFrame({"factor_source_date": dates, "prediction_month": dates.strftime("%Y-%m")})
    terms = signal_dates.merge(terms, on="prediction_month", how="left", validate="one_to_many")
    later = terms.factor_source_date.gt(terms.signal_date)
    repeated = terms.prediction_month.duplicated(keep=False)
    terms["check"] = np.select([repeated, later, terms.factor_source_date.isna(), terms.factor_source_date.lt(terms.signal_date)],
                               ["MULTIPLE_DATES", "AFTER_CUTOFF", "MISSING", "BEFORE_CUTOFF"], default="SAME_DATE")
    return terms.assign(feature=name)


def build(run):
    audit = OUT / run
    gate = json.loads((audit / "universe_gate.json").read_text(encoding="utf-8"))
    if len(gate["viable_segments"]) != 1:
        raise ValueError("未通过 A1 单一连续区间门槛")
    window, = gate["viable_segments"]
    coverage = pd.read_csv(audit / "historical_universe_coverage_monthly.csv")
    selected = coverage.loc[coverage.prediction_month.between(window["start"], window["end"])].copy()
    if len(selected) != window["total"] or not selected.gate_pass.all():
        raise ValueError("保留区间与月度覆盖证据不一致")
    panel = pd.concat([pd.read_parquet(audit / "month_end_evidence" / f"year={year}" / "status.parquet")
                       for year in selected.prediction_month.str[:4].unique()], ignore_index=True)
    panel = panel.loc[panel.prediction_month.isin(selected.prediction_month)].copy()
    panel["signal_date"] = pd.to_datetime(panel.Trddt)
    panel["exchange"] = panel.Markettype.map({"1": "SSE", "32": "SSE", "4": "SZSE", "16": "SZSE"})
    panel["asset"] = panel.Stkcd + panel.exchange.map({"SSE": ".SH", "SZSE": ".SZ"})
    panel["listing_age_days"] = (panel.signal_date - panel.list_date).dt.days.astype("Int64")
    panel["eligible_forecast_pool"] = panel.eligible
    # 信号日状态独立于订单日资格。后者留给下单日核验，也不进入模型切分。
    panel["order_day_eligible"] = pd.Series(pd.NA, dtype="boolean", index=panel.index)
    panel["trade_observed_at_signal"] = panel.suspension_state.isin(["TRADED", "PARTIAL_RESUMED_BEFORE_CLOSE"])
    if panel.duplicated(["asset", "prediction_month"]).any():
        raise ValueError("Task 04 出现同一沪深代码多类别的月度冲突")
    if panel.loc[panel.eligible, ["known_listing", "age_gt_one_year", "known_joint"]].eq(False).any().any():
        raise ValueError("未知状态进入了资格池")
    if panel.loc[panel.eligible, "st_flag"].any() or panel.loc[panel.eligible, "pt_flag"].any():
        raise ValueError("风险警示或 PT 进入了资格池")

    cfg = pd.read_csv(ROOT / "outputs/data_audit/feature_admission.csv")
    names = cfg.loc[cfg.status.isin(["CONDITIONAL", "VERIFIED"]), "feature"].tolist()
    if len(names) != 19 or len(set(names)) != len(names):
        raise ValueError("Task 03A 的 19 个准入因子未能完整载入")
    provenance = fingerprint(FACTORS)
    factors = pd.read_pickle(FACTORS)
    signal_dates = selected[["prediction_month", "signal_date"]].assign(signal_date=lambda x: pd.to_datetime(x.signal_date))
    checks = pd.concat([validate_factor_months(factors[name], signal_dates, name) for name in names], ignore_index=True)
    target = ROOT / "outputs/panel"
    target.mkdir(parents=True, exist_ok=True)
    write_csv(checks, target / "factor_cutoff_checks.csv")
    if checks.check.isin(["MULTIPLE_DATES", "AFTER_CUTOFF"]).any():
        raise ValueError("因子日期与冻结信号日冲突，请核对 factor_cutoff_checks.csv")
    features = panel.loc[panel.eligible, ["prediction_month", "signal_date", "asset"]].reset_index(drop=True)
    for name in names:
        observation_date = features.prediction_month.map(checks.loc[checks.feature.eq(name)].set_index("prediction_month").factor_source_date)
        index = pd.MultiIndex.from_arrays([observation_date, features.asset], names=["date", "asset"])
        features[name] = factors[name].reindex(index).to_numpy()
    if fingerprint(FACTORS) != provenance:
        raise ValueError("读取期间的因子文件指纹发生变化")

    # 已知退市日期只计算审计条目，不参与特征，也不以未来收益是否存在筛选面板。
    audit_counts = panel.groupby("prediction_month").agg(
        panel_rows=("asset", "size"), unknown_listing=("known_listing", lambda x: (~x).sum()),
        st_unknown=("st_known", lambda x: (~x).sum()), suspension_unknown=("suspension_known", lambda x: (~x).sum()))
    retained = panel.loc[panel.eligible & panel.delist_date.notna()].groupby("prediction_month").size()
    audit_counts["eligible_pre_delisting"] = retained.reindex(audit_counts.index, fill_value=0)
    reasons = panel.groupby(["prediction_month", "exclusion_reason"]).size().unstack(fill_value=0).add_prefix("reason_")
    attrition = selected.merge(audit_counts.join(reasons), on="prediction_month", validate="one_to_one")
    exceptions = panel.loc[~panel.known_listing | (panel.age_gt_one_year & (~panel.known_joint | panel.pt_flag))]
    write_csv(attrition, target / "sample_attrition_monthly.csv")
    write_csv(exceptions, target / "universe_exceptions.csv")
    panel.to_parquet(target / "universe_monthly.parquet", index=False)
    features.to_parquet(target / "eligible_factor_snapshot.parquet", index=False)
    metadata = dict(run=run, window=window, factor_sha256=provenance[2], features=names,
                    panel_rows=len(panel), eligible=len(features), known_pre_delisting=int(audit_counts.eligible_pre_delisting.sum()),
                    factor_cutoff=checks.check.value_counts().to_dict())
    (target / "universe_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    build(parser.parse_args().run)
