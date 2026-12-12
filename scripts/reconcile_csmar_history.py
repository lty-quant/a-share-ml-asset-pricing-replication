"""逐年比较 CSMAR 导出并登记唯一证券日、冲突和日期覆盖。"""

import argparse
from collections import defaultdict
from itertools import combinations
import json
import os

import pandas as pd

from .audit_csmar_history import FIELDS, KEY, MARKETS, OUT, ROOT, fingerprint, integer_codes


NEW, OLD = "174310007", "150018959"
VERSION = os.environ.get("PAPER_REPLICATION_CALENDAR_VERSION", "calendar_run")
SUSP_FIELDS = ["Stkcd", "Suspdate", "MarketType", "AllDay", "Hours", "ST"]
PROVENANCE = ["source_file", "source_row"]


def write_csv(rows, path):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def calendar_inputs():
    # 只读取前次授权保存的日历，并按原请求清单复核哈希。
    manifest = pd.read_csv(ROOT / f"outputs/data_audit/historical_status_{VERSION}.csv", dtype=str)
    manifest = manifest.loc[manifest["phase"].eq("calendar") & manifest["status"].eq("ok")]
    calendars = []
    for item in manifest.itertuples(index=False):
        path = ROOT / item.sample_path
        if fingerprint(path)[2] != item.sha256:
            raise ValueError(f"日历输入哈希发生变化：{item.sample_path}")
        calendars.append(pd.read_csv(path, dtype=str))
    calendar = pd.concat(calendars, ignore_index=True)
    if calendar.duplicated(["exchange", "cal_date"]).any():
        raise ValueError("日历存在重复交易所日期")
    sessions = {
        exchange: pd.DatetimeIndex(pd.to_datetime(group.loc[group.is_open.eq("1"), "cal_date"])).sort_values()
        for exchange, group in calendar.groupby("exchange")
    }
    if not sessions["SSE"].equals(sessions["SZSE"]):
        raise ValueError("两所交易日不同，请分别核验日历")
    return sessions["SSE"]


def compare_exports(frame, common_fields, year):
    old = frame.loc[frame.source_file.str.startswith(OLD), common_fields]
    new = frame.loc[frame.source_file.str.startswith(NEW), common_fields]
    old_index, new_index = [pd.MultiIndex.from_frame(part[KEY]) for part in (old, new)]
    baseline = dict(year=year, old_rows=len(old), new_rows=len(new),
                    old_code_count=old.Stkcd.nunique(), new_code_count=new.Stkcd.nunique(),
                    old_markets="|".join(sorted(old.Markettype.unique())),
                    new_markets="|".join(sorted(new.Markettype.unique())),
                    old_duplicate_rows=int(old_index.duplicated(keep=False).sum()),
                    new_duplicate_rows=int(new_index.duplicated(keep=False).sum()))
    if not old_index.is_unique or not new_index.is_unique:
        return baseline, [], set(old.Stkcd), set(new.Stkcd)
    matched = new_index.get_indexer(old_index)
    mask = matched >= 0
    left = old.loc[mask].reset_index(drop=True)
    right = new.iloc[matched[mask]].reset_index(drop=True)
    matched_exact = pd.Series(True, index=left.index)
    differences = []
    for field in common_fields:
        equal = left[field].eq(right[field]).fillna(False) | (left[field].isna() & right[field].isna())
        matched_exact &= equal
        differences.append(dict(year=year, field=field, mismatched=int((~equal).sum())))
    baseline.update(matched=int(mask.sum()), old_only=int((~mask).sum()), new_only=len(new) - int(mask.sum()),
                    matched_exact=int(matched_exact.sum()), mismatched=int((~matched_exact).sum()))
    return baseline, differences, set(old.Stkcd), set(new.Stkcd)


def reconcile(frame, key, payload):
    # 所有原值一致的重复键保留一个。任一字段冲突时保留全部原行供复核。
    duplicate = frame.duplicated(key, keep=False)
    distinct = frame.loc[duplicate, payload].drop_duplicates()
    conflicts = pd.MultiIndex.from_frame(distinct.loc[distinct.duplicated(key, keep=False), key]).unique()
    conflict_mask = pd.MultiIndex.from_frame(frame[key]).isin(conflicts) if len(conflicts) else False
    conflicting_rows = frame.loc[conflict_mask].copy() if len(conflicts) else frame.head(0).copy()
    clean = frame.loc[~conflict_mask] if len(conflicts) else frame
    # 旧 2012—2016 导出仅用于对照，旧文件独有行也不混入正式候选来源。
    clean = clean.loc[~clean.source_file.str.startswith(OLD)].drop_duplicates(key)
    return clean, conflicting_rows, int(duplicate.sum()), len(conflicts)


def interval_coverage(observed, sessions):
    month_data = observed["Trddt"].str[:7]
    calendar = pd.Series(sessions.strftime("%Y-%m-%d"))
    result = []
    for month in sorted(set(month_data) | set(calendar.str[:7])):
        all_days = set(observed.loc[month_data.eq(month), "Trddt"])
        expected = set(calendar.loc[calendar.str.startswith(month)])
        for market in sorted(MARKETS):
            part = observed.loc[month_data.eq(month) & observed.Markettype.eq(market)]
            days = set(part.Trddt)
            result.append(dict(month=month, market=market, rows=len(part), codes=part.Stkcd.nunique(),
                               any_market_open_days_seen=len(all_days & expected), expected_open_days=len(expected),
                               market_open_days_seen=len(days & expected), empty_market_month=part.empty,
                               dates_without_rows="|".join(sorted(expected - days)),
                               market_dates_off_calendar="|".join(sorted(days - expected)) if expected else ""))
    return result


def daily_quality(frame, sessions, year):
    # 仅相邻交易所开市日对比。曾停牌或跨年衔接独立列为未检验，避免错误对比。
    fields = ["Adjprcwd", "Adjprcnd", "Dretwd", "Dretnd", "Clsprc", "Dnshrtrd"]
    rows = frame.loc[frame.Markettype.isin(MARKETS), [*KEY, *fields]].copy()
    rows.sort_values(KEY[:1] + KEY[2:] + KEY[1:2], inplace=True)
    for field in fields:
        rows[field] = pd.to_numeric(rows[field], errors="coerce")
    order = {date: i for i, date in enumerate(sessions.strftime("%Y-%m-%d"))}
    rows["open_day"] = rows.Trddt.map(order)
    grouped = rows.groupby(["Stkcd", "Markettype"], sort=False)
    consecutive = rows.open_day.sub(grouped.open_day.shift()).eq(1)
    result = dict(year=year, rows=len(rows), consecutive_pairs=int(consecutive.sum()))
    for adjusted, ret in [("Adjprcwd", "Dretwd"), ("Adjprcnd", "Dretnd")]:
        previous = grouped[adjusted].shift()
        valid = consecutive & previous.gt(0) & rows[adjusted].gt(0) & rows[ret].notna()
        discrepancy = (rows.loc[valid, adjusted].div(previous.loc[valid]).sub(1) - rows.loc[valid, ret]).abs()
        result[f"{ret}_pairs"] = int(valid.sum())
        result[f"{ret}_difference_gt_0_0001"] = int(discrepancy.gt(0.0001).sum())
        result[f"{ret}_difference_gt_0_01"] = int(discrepancy.gt(0.01).sum())
    # 遇到可能公司行为时，记录不含本地价格文件的 CSMAR 内部样本。
    sample = rows.loc[(rows.Dretwd - rows.Dretnd).abs().gt(0.01)].head(5)
    return result, sample.drop(columns="open_day")


def inspect(run):
    folder = OUT / run
    inputs = pd.concat([pd.read_csv(folder / f"file_manifest_{kind}.csv", dtype=str) for kind in ("csv", "xlsx")])
    fields = pd.concat([pd.read_csv(folder / f"field_audit_{kind}.csv") for kind in ("csv", "xlsx")])
    write_csv(inputs, folder / "file_manifest.csv")
    write_csv(fields, folder / "field_audit.csv")
    comparator_fields = [set(f.split("|")) for f in inputs.loc[inputs.export_id.isin([OLD, NEW]), "fields"]]
    common_fields = [f for f in FIELDS if all(f in schema for schema in comparator_fields)]
    if not comparator_fields or not set(KEY).issubset(common_fields):
        raise ValueError("新旧导出缺失必要比较字段")
    parts = defaultdict(list)
    for kind in ("csv", "xlsx"):
        for name in json.loads((folder / f"partition_index_{kind}.json").read_text(encoding="utf-8")):
            table, partition, _ = name.split("/")
            parts[table, partition].append(folder / "source_partitions" / name)
    sessions = calendar_inputs()
    annual, months, per_field, comparisons, price_tests = [], [], [], [], []
    corp_samples, file_dates = [], defaultdict(set)
    old_codes, new_codes = set(), set()
    for (table, partition), files in sorted(parts.items()):
        frame = pd.concat([pd.read_parquet(path) for path in sorted(files)], ignore_index=True)
        year = partition.split("=")[1]
        payload = FIELDS if table == "daily" else SUSP_FIELDS
        frame = frame.reindex(columns=payload + PROVENANCE)
        target = folder / table / partition
        target.mkdir(parents=True, exist_ok=True)
        if year == "invalid":
            frame.to_parquet(target / "invalid_keys.parquet", index=False)
            continue
        key = KEY if table == "daily" else SUSP_FIELDS[:3]
        frame[key[2]] = integer_codes(frame[key[2]])
        if table == "daily":
            frame["Trdsta"] = integer_codes(frame["Trdsta"])
        date = key[1]
        for name, group in frame.groupby("source_file", sort=False):
            file_dates[name].update(group[date].unique())
        if table == "daily" and frame.source_file.str.startswith((OLD, NEW)).any():
            stats, differences, old, new = compare_exports(frame, common_fields, year)
            comparisons.append(stats)
            per_field.extend(differences)
            old_codes.update(old)
            new_codes.update(new)
        clean, conflicts, duplicate_rows, conflict_keys = reconcile(frame, key, payload)
        clean.to_parquet(target / f"{table}.parquet", index=False)
        if len(conflicts):
            conflicts.to_parquet(target / "conflicts.parquet", index=False)
        annual.append(dict(table=table, year=year, raw_rows=len(frame), canonical_rows=len(clean),
                           duplicate_rows=duplicate_rows, conflict_rows=len(conflicts), conflict_keys=conflict_keys,
                           codes=clean.Stkcd.nunique(), date_from=clean[date].min(), date_to=clean[date].max()))
        if table == "daily":
            months.extend(interval_coverage(clean[[*KEY]], sessions[sessions.year == int(year)]))
            quality, sample = daily_quality(clean, sessions, year)
            price_tests.append(quality)
            corp_samples.append(sample)
        print(f"{table} {year}: {len(frame)} raw, {len(clean)} canonical, {conflict_keys} conflict keys", flush=True)
    overlaps = []
    for left, right in combinations(inputs.itertuples(index=False), 2):
        if left.table != right.table:
            continue
        common = file_dates[left.source_file] & file_dates[right.source_file]
        if common:
            overlaps.append(dict(file_a=left.source_file, file_b=right.source_file, shared_days=len(common),
                                 first=min(common), last=max(common), same_sha256=left.sha256 == right.sha256))
    for name, rows in [("annual_audit", annual), ("market_month_coverage", months), ("file_date_overlaps", overlaps),
                       ("old_new_comparison", comparisons), ("old_new_field_differences", per_field),
                       ("adjusted_return_crosscheck", price_tests), ("corporate_action_samples", pd.concat(corp_samples))]:
        write_csv(rows, folder / f"{name}.csv")
    comparison_summary = dict(old_distinct_codes=len(old_codes), new_distinct_codes=len(new_codes), fields=common_fields,
                              years=[row["year"] for row in comparisons])
    (folder / "old_new_comparison_summary.json").write_text(json.dumps(comparison_summary, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    inspect(parser.parse_args().run)
