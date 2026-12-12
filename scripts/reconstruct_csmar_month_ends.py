"""按冻结 A1/A2 协议生成历史状态审计和可复算的月末覆盖率。"""

import argparse
import json

import numpy as np
import pandas as pd

from .audit_csmar_history import KEY, MARKETS, OUT, ROOT, fingerprint
from .reconcile_csmar_history import VERSION, calendar_inputs, write_csv


STATUS_NAMES = dict(zip(map(str, range(1, 17)),
                        "NORMAL ST *ST S SST S*ST G GST G*ST U UST U*ST N NST N*ST PT".split()))
ST = {"ST", "*ST", "SST", "S*ST", "GST", "G*ST", "UST", "U*ST", "NST", "N*ST"}
BOARD = {("SSE", "主板"): "1", ("SZSE", "主板"): "4", ("SZSE", "创业板"): "16", ("SSE", "科创板"): "32"}
RESUME_SOURCE = "https://www.szse.cn/market/periodical/documents/t20041229_522008.html"


def exchange_resume_evidence():
    # 深交所《证券停牌情况》逐行列明此批 A 股 2003-10-31 开市停牌、当日 10:30 复牌。
    # 仅录入日期与时间明确的 A 股记录。依旧要求同日 CSMAR 部分停牌与正成交交叉确认。
    codes = """
        000035 000036 000088 000402 000417 000505 000506 000509 000510 000522 000539
        000540 000558 000566 000568 000601 000615 000637 000672 000685 000687 000699
        000707 000725 000732 000738 000739 000758 000760 000818 000825 000829 000839
        000860 000868 000876 000882 000959 000968 000997 000999
    """.split()
    return pd.DataFrame(dict(Stkcd=codes, Markettype="4", Trddt="2003-10-31", resume_time="10:30",
                             resume_source=RESUME_SOURCE))


def roster_inputs():
    path = ROOT / "outputs/data_audit/download_manifest.csv"
    manifest = pd.read_csv(path, dtype=str)
    manifest = manifest.loc[manifest.api.eq("stock_basic") & manifest["path"].str.contains("stock_basic_(?:SSE|SZSE)_[LDP]\\.csv", regex=True)]
    manifest = manifest.drop_duplicates("path")
    if len(manifest) != 6:
        raise ValueError("历史证券名录的六个输入未齐全")
    rosters = []
    for item in manifest.itertuples(index=False):
        input_path = ROOT / item.path
        if fingerprint(input_path)[2] != item.sha256:
            raise ValueError(f"历史证券名录哈希发生变化：{item.path}")
        rosters.append(pd.read_csv(input_path, dtype=str).assign(roster_source=item.path))
    roster = pd.concat(rosters, ignore_index=True)
    roster["Stkcd"] = roster.ts_code.str.extract(r"^([0-9]{6})\.(?:SH|SZ)$")[0]
    roster["Markettype"] = [BOARD.get(pair) for pair in zip(roster.exchange, roster.market)]
    for field in ["list_date", "delist_date"]:
        roster[field] = pd.to_datetime(roster[field], format="%Y%m%d", errors="raise")
    valid = roster.Markettype.notna() & roster.Stkcd.notna()
    qualifying = roster.loc[valid, ["Stkcd", "Markettype", "ts_code", "list_date", "delist_date", "roster_source"]].copy()
    if qualifying.duplicated(["Stkcd", "Markettype"]).any() or qualifying.list_date.isna().any():
        raise ValueError("历史证券名录键或上市日期不满足审核条件")
    qualifying["anniversary"] = qualifying.list_date + pd.DateOffset(years=1)
    return qualifying, roster.loc[~valid, ["ts_code", "exchange", "market", "list_date", "delist_date", "roster_source"]]


def month_roster(roster, date):
    # 上市和退市使用历史有效日期，当前名称和 L/D 不进入这项判断。
    date = pd.Timestamp(date)
    active = roster.list_date.le(date) & (roster.delist_date.isna() | roster.delist_date.gt(date))
    selected = roster.loc[active].copy()
    selected["age_gt_one_year"] = selected.anniversary.lt(date)
    return selected


def daily_inputs(folder, table, year):
    path = folder / table / f"year={year}"
    cols = (KEY + ["Trdsta", "Dnshrtrd", "source_file", "source_row"] if table == "daily" else
            ["Stkcd", "Suspdate", "MarketType", "AllDay", "Hours", "ST", "source_file", "source_row"])
    target = path / f"{table}.parquet"
    rows = pd.read_parquet(target, columns=cols) if target.exists() else pd.DataFrame(columns=cols)
    target = path / "conflicts.parquet"
    conflicts = pd.read_parquet(target, columns=cols[:3]) if target.exists() else pd.DataFrame(columns=cols[:3])
    if table == "suspension":
        new = {"Suspdate": "Trddt", "MarketType": "Markettype", "ST": "susp_st",
               "source_file": "susp_source_file", "source_row": "susp_source_row"}
        rows, conflicts = rows.rename(columns=new), conflicts.rename(columns=new)
    return rows.loc[rows.Markettype.isin(MARKETS)], conflicts.loc[conflicts.Markettype.isin(MARKETS)]


def classify(frame):
    # 精确截至日状态。没有行情也没有同期停牌记录时，不能从缺失推断正常。
    label = frame.Trdsta.map(STATUS_NAMES)
    daily_st = label.isin(ST).astype("boolean").where(label.notna(), pd.NA)
    susp_st = frame.susp_st.map({"Y": True, "N": False}).astype("boolean")
    trade = pd.to_numeric(frame.Dnshrtrd, errors="coerce").gt(0).fillna(False)
    full = frame.AllDay.eq("Y").fillna(False)
    partial = frame.AllDay.eq("N").fillna(False)
    resumed = frame["resume_time"].notna() & partial & trade
    liq_invalid = frame.susp_source_file.notna() & ~(full | partial)
    st_conflict = (daily_st.ne(susp_st) & daily_st.notna() & susp_st.notna()).fillna(False)
    source_conflict = frame.daily_key_conflict | frame.susp_key_conflict
    suspension_conflict = full & trade
    st_known = (daily_st.notna() | susp_st.notna()) & ~st_conflict & ~source_conflict
    st = daily_st.fillna(susp_st).where(st_known, pd.NA)
    suspension = pd.Series("UNKNOWN", index=frame.index)
    suspension.loc[trade & ~full & ~partial & ~liq_invalid] = "TRADED"
    suspension.loc[full & ~trade] = "FULL_DAY"
    # 有盘中成交可确认并非全日停牌。只有停牌时长无法验证收盘前是否复牌。
    suspension.loc[partial & trade] = "PARTIAL_TRADED_CLOSE_UNKNOWN"
    suspension.loc[partial & ~trade] = "PARTIAL_NO_TRADE_CLOSE_UNKNOWN"
    suspension.loc[resumed] = "PARTIAL_RESUMED_BEFORE_CLOSE"
    suspension.loc[suspension_conflict | source_conflict] = "CONFLICT"
    suspension_known = suspension.isin(["TRADED", "FULL_DAY", "PARTIAL_RESUMED_BEFORE_CLOSE"])
    known = st_known & suspension_known
    pt = label.eq("PT").fillna(False)
    result = frame.assign(trading_status=label, st_flag=st, st_known=st_known, st_conflict=st_conflict, pt_flag=pt,
                          suspension_state=suspension, suspension_known=suspension_known, known_joint=known)
    # Trdsta、LIQ 的观察日期有证据；不把快照日期伪作公告、最初实施或撤销日。
    result["st_status_observation_date"] = result.Trddt.where(st_known)
    result["st_evidence"] = np.select(
        [st_known & daily_st.notna() & susp_st.notna(), st_known & daily_st.notna(), st_known & susp_st.notna()],
        ["TRD_Dalyr+LIQ_SUSPENSION", "TRD_Dalyr", "LIQ_SUSPENSION"], default="UNKNOWN")
    result["st_announcement_date"] = pd.NaT
    result["st_initial_effective_date"] = pd.NaT
    result["st_removal_date"] = pd.NaT
    result["exclusion_reason"] = np.select(
        [~frame.known_listing, ~frame.age_gt_one_year, source_conflict, st_conflict, suspension_conflict,
         pt, ~st_known & ~suspension_known, ~st_known, ~suspension_known,
         st.fillna(False), suspension.eq("FULL_DAY")],
        ["LISTING_OR_BOARD_UNKNOWN", "LISTED_AT_MOST_ONE_YEAR", "SOURCE_KEY_CONFLICT", "ST_CONFLICT",
         "FULL_DAY_VS_POSITIVE_VOLUME", "PT_POLICY_UNRESOLVED", "ST_AND_SUSPENSION_UNKNOWN", "ST_UNKNOWN",
         "SUSPENSION_UNKNOWN", "ST", "FULL_DAY_SUSPENSION"], default="ELIGIBLE")
    result["eligible"] = result.exclusion_reason.eq("ELIGIBLE")
    return result


def evaluate(monthly):
    # 连续区间必须覆盖固定验证和测试期，只能裁切两端，训练收益月至少 60。
    months = monthly.prediction_month
    failed = monthly.loc[~monthly.gate_pass, "prediction_month"].tolist()
    passed = [(rows.prediction_month.iloc[0], rows.prediction_month.iloc[-1])
              for _, rows in monthly.loc[monthly.gate_pass].groupby((~monthly.gate_pass).cumsum())]
    candidates = []
    for start, end in passed[-1:]:
        # 保留最后可用月份。若后面仍有通过月份，不能把中间缺口当作尾部裁切。
        retained = monthly.loc[months.between(start, end)]
        realized = retained.next_month_end.str[:7]
        train = int(realized.le("2008-12").sum())
        validation = int(realized.between("2009-01", "2011-12").sum())
        test_2012 = int(realized.between("2012-01", "2012-12").sum())
        if train >= 60 and validation == 36 and test_2012 == 12:
            candidates.append(dict(start=start, end=end, train_months=train, validation_months=validation,
                                   test_2012_months=test_2012, total=len(retained)))
    return dict(failed_months=failed, uninterrupted_pass_segments=passed, viable_segments=candidates)


def record_month(item, roster, daily, suspension, conflict_days, conflict_susp, first_date, exchange_resume):
    by = ["Stkcd", "Markettype"]
    date = item.signal_date
    trade = daily.loc[daily.Trddt.eq(date)].drop(columns="Trddt")
    halt = suspension.loc[suspension.Trddt.eq(date)].drop(columns="Trddt")
    daily_duplicates = conflict_days.loc[conflict_days.Trddt.eq(date), by].drop_duplicates()
    susp_duplicates = conflict_susp.loc[conflict_susp.Trddt.eq(date), by].drop_duplicates()
    selected = month_roster(roster, date)
    evidence = pd.concat([trade[by], halt[by], daily_duplicates, susp_duplicates]).drop_duplicates()
    result = selected.merge(evidence, on=by, how="outer", indicator="listing_match", validate="one_to_one")
    result["known_listing"] = result.listing_match.ne("right_only")
    result["age_gt_one_year"] = result.age_gt_one_year.eq(True).fillna(False)
    result.drop(columns="listing_match", inplace=True)
    result = result.merge(trade, on=by, how="left", validate="one_to_one").merge(halt, on=by, how="left", validate="one_to_one")
    result = result.merge(daily_duplicates.assign(daily_key_conflict=True), on=by, how="left", validate="one_to_one")
    result = result.merge(susp_duplicates.assign(susp_key_conflict=True), on=by, how="left", validate="one_to_one")
    for field in ["daily_key_conflict", "susp_key_conflict"]:
        result[field] = result[field].eq(True).fillna(False)
    result = result.merge(first_date, on=by, how="left", validate="one_to_one")
    result["first_dated_observation_asof"] = result.first_dated_observation_asof.where(result.first_dated_observation_asof.le(date))
    result["prediction_month"] = item.prediction_month
    result["Trddt"] = date
    result = result.merge(exchange_resume, on=KEY, how="left", validate="one_to_one")
    result = classify(result)
    # 对有来源记录但不在当期名录的证券，区分缺代码、类别及有效期冲突。
    same_category = pd.MultiIndex.from_frame(result[by]).isin(pd.MultiIndex.from_frame(roster[by]))
    result["listing_exception"] = np.select(
        [result.known_listing, same_category, result.Stkcd.isin(roster.Stkcd)],
        ["", "OUTSIDE_ROSTER_EFFECTIVE_DATES", "ROSTER_BOARD_MISMATCH"], default="CODE_ABSENT_FROM_ROSTER")
    pool = result.loc[result.known_listing & result.age_gt_one_year]
    observed = len(pool)
    identified = int(pool.known_joint.sum())
    present_without_roster = int((~result.known_listing).sum())
    seen_status = int(pool.first_dated_observation_asof.notna().sum())
    traded = pool.suspension_state.isin(["TRADED", "PARTIAL_RESUMED_BEFORE_CLOSE"]) & ~pool.pt_flag
    vendor_normal = traded & pool.trading_status.eq("NORMAL")

    def rate(count, total):
        return count / total if total else np.nan

    summary = dict(prediction_month=item.prediction_month, signal_date=date, next_month_end=item.next_month_end,
                   roster_total=len(selected), observed_outside_active_roster=present_without_roster,
                   total_observed_or_rostered=len(result), age_eligible=observed,
                   roster_coverage=rate(len(selected), len(result)),
                   roster_listing_with_dated_evidence=seen_status, roster_dated_corroboration=rate(seen_status, observed),
                   st_identified=int(pool.st_known.sum()), suspension_identified=int(pool.suspension_known.sum()),
                   normal_trading_count=int(traded.sum()), vendor_normal_status_count=int(vendor_normal.sum()),
                   st_positive=int(pool.st_flag.sum()), full_day_suspension=int(pool.suspension_state.eq("FULL_DAY").sum()),
                   partial_suspension=int(pool.suspension_state.str.startswith("PARTIAL").sum()), pt_count=int(pool.pt_flag.sum()),
                   partial_resumed_before_close=int(pool.suspension_state.eq("PARTIAL_RESUMED_BEFORE_CLOSE").sum()),
                   identified=identified, unknown=observed - identified, investable=int(pool.eligible.sum()),
                   st_coverage=rate(int(pool.st_known.sum()), observed),
                   suspension_coverage=rate(int(pool.suspension_known.sum()), observed),
                   normal_trading_share=rate(int(traded.sum()), observed),
                   vendor_normal_status_share=rate(int(vendor_normal.sum()), observed),
                   investable_share=rate(int(pool.eligible.sum()), observed),
                   joint_coverage=rate(identified, observed),
                   joint_coverage_if_unlisted_observed_all_old_enough=rate(identified, observed + present_without_roster),
                   gate_pass=observed > 0 and 10 * identified >= 9 * observed)
    return result, summary


def reconstruct(run):
    folder = OUT / run
    calendar = calendar_inputs()
    observed_month_ends = pd.Series(calendar).groupby(calendar.to_period("M")).max().dt.strftime("%Y-%m-%d")
    months = pd.read_csv(ROOT / f"outputs/data_audit/calendar_rf_coverage_{VERSION}.csv", dtype=str)
    if len(months) != 293 or not months.prediction_month.is_unique:
        raise ValueError("候选月数量与冻结协议不一致")
    for item in months.itertuples(index=False):
        month = pd.Period(item.prediction_month, "M")
        index = calendar.get_loc(pd.Timestamp(item.signal_date))
        if (item.signal_date != observed_month_ends.loc[month] or
                item.next_month_end != observed_month_ends.loc[month + 1] or
                pd.Timestamp(item.rf_record_date) not in calendar[max(0, index - 5):index] or not np.isfinite(float(item.yield_percent))):
            raise ValueError(f"信号、标签日历端点或 RF 不满足 A1/B2：{month}")
    roster, excluded_roster = roster_inputs()
    resumes = exchange_resume_evidence()
    write_csv(resumes, folder / "exchange_resume_evidence.csv")
    write_csv(excluded_roster, folder / "unclassified_roster_records.csv")
    summaries, panels = [], []
    last_known_first = pd.DataFrame(columns=["Stkcd", "Markettype", "first_dated_observation_asof"])
    historical_only = {}
    roster_keys = pd.MultiIndex.from_frame(roster[["Stkcd", "Markettype"]])
    for year, monthly in months.groupby(months.prediction_month.str[:4]):
        trade, trade_conflicts = daily_inputs(folder, "daily", year)
        susp, susp_conflicts = daily_inputs(folder, "suspension", year)
        keys = ["Stkcd", "Markettype"]
        dated = pd.concat([trade[[*keys, "Trddt"]], susp[[*keys, "Trddt"]]], ignore_index=True)
        # 未来年度观察不进入当期。年度内首次见到日期必须早于或等于当期才可作佐证。
        seen = dated.groupby(keys, as_index=False).Trddt.min().rename(columns={"Trddt": "first_dated_observation_asof"})
        end = monthly.signal_date.max()
        for row in seen.loc[~pd.MultiIndex.from_frame(seen[keys]).isin(roster_keys) &
                            seen.first_dated_observation_asof.le(end)].itertuples(index=False):
            historical_only.setdefault((row.Stkcd, row.Markettype), row.first_dated_observation_asof)
        last_known_first = pd.concat([last_known_first, seen]).drop_duplicates(keys, keep="first")
        for item in monthly.itertuples(index=False):
            rows, summary = record_month(item, roster, trade, susp, trade_conflicts, susp_conflicts, last_known_first, resumes)
            panels.append(rows)
            summaries.append(summary)
        print(f"{year}: {sum(row['gate_pass'] for row in summaries[-len(monthly):])}/{len(monthly)} months pass A1", flush=True)
    panel = pd.concat(panels, ignore_index=True)
    coverage = pd.DataFrame(summaries)
    if panel.duplicated(["Stkcd", "Markettype", "prediction_month"]).any():
        raise ValueError("状态审计包含重复同市场证券月")
    exceptions = panel.loc[~panel.known_listing | (panel.age_gt_one_year & (~panel.known_joint | panel.pt_flag))]
    write_csv(exceptions[["prediction_month", "Trddt", "Stkcd", "Markettype", "ts_code", "list_date", "delist_date",
                         "exclusion_reason", "listing_exception", "trading_status", "suspension_state", "st_evidence",
                         "source_file", "susp_source_file"]],
              folder / "unknown_stock_months.csv")
    write_csv([dict(Stkcd=key[0], Markettype=key[1], first_dated_observation=date)
               for key, date in historical_only.items()], folder / "dated_codes_outside_roster.csv")
    write_csv(coverage, folder / "historical_universe_coverage_monthly.csv")
    annual = coverage.groupby(coverage.prediction_month.str[:4].rename("year")).agg(
        months=("gate_pass", "size"), passing_months=("gate_pass", "sum"), roster_stock_months=("roster_total", "sum"),
        age_eligible_stock_months=("age_eligible", "sum"), identified_stock_months=("identified", "sum"),
        unknown_stock_months=("unknown", "sum"), investable_stock_months=("investable", "sum"),
        minimum_joint_coverage=("joint_coverage", "min"), mean_joint_coverage=("joint_coverage", "mean"))
    write_csv(annual.reset_index(), folder / "historical_universe_coverage_annual.csv")
    write_csv(panel.groupby(["prediction_month", "exclusion_reason"], dropna=False).size().rename("rows").reset_index(),
              folder / "monthly_exclusion_reasons.csv")
    june = panel.loc[panel.prediction_month.eq("2002-06") & panel.known_listing & panel.age_gt_one_year & ~panel.known_joint]
    early, _ = daily_inputs(folder, "daily", "2002")
    sessions_around_june = calendar[(calendar >= "2002-06-21") & (calendar <= "2002-07-05")].strftime("%Y-%m-%d")
    adjacent = early.loc[early.Trddt.isin(sessions_around_june) & early.Trddt.ne("2002-06-28")]
    adjacent = adjacent.merge(june[["Stkcd", "Markettype"]], on=["Stkcd", "Markettype"], how="inner")
    # 邻日只用于诊断为何缺行，不改变信号日状态或覆盖率。
    write_csv(adjacent[[*KEY, "Trdsta", "Dnshrtrd", "source_file", "source_row"]], folder / "june_2002_adjacent_evidence.csv")
    # 候选期的审计结果放在审计目录。Task 04 正式面板必须由 A1 准入决定。
    for year, block in panel.groupby(panel.prediction_month.str[:4]):
        target = folder / "month_end_evidence" / f"year={year}"
        target.mkdir(parents=True, exist_ok=True)
        block.to_parquet(target / "status.parquet", index=False)
    (folder / "universe_gate.json").write_text(json.dumps(evaluate(coverage), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    reconstruct(parser.parse_args().run)
