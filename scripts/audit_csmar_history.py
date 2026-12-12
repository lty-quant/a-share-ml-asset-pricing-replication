"""扫描已授权 CSMAR 历史输入，保留原字段和来源，按年核对证券日主键。"""

import argparse
from collections import Counter
from itertools import islice
import json
import re
from zipfile import ZipFile

from lxml import etree
import numpy as np
import pandas as pd

from .audit_existing_data import DATA, ROOT, fingerprint


OUT = ROOT / "outputs/csmar_history"
KEY = ["Stkcd", "Trddt", "Markettype"]
MARKETS = {"1", "4", "16", "32"}
FIELDS = (
    "Stkcd Trddt Opnprc Hiprc Loprc Clsprc Dnshrtrd Dnvaltrd Dsmvosd Dsmvtll "
    "Dretwd Dretnd Adjprcwd Adjprcnd Markettype Capchgdt Trdsta Ahshrtrd_D "
    "Ahvaltrd_D PreClosePrice ChangeRatio LimitDown LimitUp LimitStatus"
).split()
XLSX_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
PRICE_FIELDS = {"Opnprc", "Hiprc", "Loprc", "Clsprc", "Adjprcwd", "Adjprcnd", "PreClosePrice", "LimitDown", "LimitUp"}
AMOUNT_FIELDS = {"Dnshrtrd", "Dnvaltrd", "Dsmvosd", "Dsmvtll", "Ahshrtrd_D", "Ahvaltrd_D", "Hours"}


def inventory():
    """只定位用户授权的两张 CSMAR 表，匹配实际文件而非目录日期。"""
    return sorted(p for p in DATA.glob("*/*")
                  if re.fullmatch(r"TRD_Dalyr\d*|LIQ_SUSPENSION", p.stem)
                  and p.suffix.lower() in (".csv", ".xlsx"))


def xlsx_rows(path):
    # 这些导出的表头维度写成一列。按列地址解析原始单元格值，而非依赖 dimension。
    with ZipFile(path) as archive:
        sheets = [n for n in archive.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)]
        if len(sheets) != 1:
            raise ValueError(f"需要复核多工作表结构：{path.name}")
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            shared = ["".join(node.itertext()) for node in etree.fromstring(archive.read("xl/sharedStrings.xml"))]
        with archive.open(sheets[0]) as xml:
            for _, row in etree.iterparse(xml, events=("end",), tag=XLSX_NS + "row", no_network=True):
                values = []
                for cell in row:
                    address = cell.attrib["r"]
                    index = ord(address[0]) - ord("A")
                    if not address[1:].isdigit() or not 0 <= index < 24:
                        raise ValueError("超出已核实的 CSMAR 工作表列范围")
                    values.extend([None] * (index + 1 - len(values)))
                    kind = cell.get("t")
                    if kind == "inlineStr":
                        text = "".join(cell[0].itertext()) if len(cell) else None
                    else:
                        text = cell.findtext(XLSX_NS + "v")
                        if kind == "s" and text is not None:
                            text = shared[int(text)]
                    values[index] = text or None
                row.clear()
                while row.getprevious() is not None:
                    del row.getparent()[0]
                yield values


def frames(path):
    if path.suffix.lower() == ".csv":
        yield from pd.read_csv(path, dtype="string[pyarrow]", keep_default_na=False, na_values=[""],
                               encoding="utf-8-sig", chunksize=150_000)
    else:
        rows = xlsx_rows(path)
        fields = next(rows)
        next(rows)  # 标题说明
        next(rows)  # 单位说明
        while batch := list(islice(rows, 75_000)):
            yield pd.DataFrame([r + [None] * (len(fields) - len(r)) for r in batch],
                               columns=fields, dtype="string[pyarrow]")


def field_totals(series, name):
    result = {"non_null": int(series.notna().sum()), "invalid": 0, "flagged": 0,
              "min": None, "max": None}
    if name == "Stkcd":
        result["invalid"] = int((series.notna() & ~series.str.fullmatch(r"[0-9]{6}", na=False)).sum())
    elif name in ("Trddt", "Capchgdt", "Suspdate"):
        result["invalid"] = int((series.notna() & pd.to_datetime(series, format="%Y-%m-%d", errors="coerce").isna()).sum())
    elif name in ("AllDay", "ST"):
        result["invalid"] = int((series.notna() & ~series.isin(["Y", "N"])).sum())
    else:
        numeric = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        finite = numeric[np.isfinite(numeric)]
        result["invalid"] = result["non_null"] - len(finite)
        if len(finite):
            result["min"], result["max"] = float(finite.min()), float(finite.max())
            if name in PRICE_FIELDS:
                result["flagged"] = int((finite <= 0).sum())
            elif name in AMOUNT_FIELDS:
                result["flagged"] = int((finite < 0).sum())
            elif name in ("Dretwd", "Dretnd", "ChangeRatio"):
                result["flagged"] = int(((finite < -1) | (finite > 1)).sum())
            elif name == "Trdsta":
                result["invalid"] += int((~np.isin(finite, np.arange(1, 17))).sum())
            elif name in ("Markettype", "MarketType"):
                result["invalid"] += int((~np.isin(finite, [1, 2, 4, 8, 16, 32, 64])).sum())
            elif name == "LimitStatus":
                result["invalid"] += int((~np.isin(finite, [-1, 0, 1])).sum())
    return result


def accumulate(current, new):
    for key in ("non_null", "invalid", "flagged"):
        current[key] += new[key]
    for key, combine in (("min", min), ("max", max)):
        if new[key] is not None:
            current[key] = new[key] if current[key] is None else combine(current[key], new[key])


def integer_codes(series):
    # Excel 数字单元格可能把整数码写为 4.0。分区校验按码值，源分区保留原值。
    return series.str.replace(r"^([0-9]+)\.0+$", r"\1", regex=True)


def stage_file(path, stage, staged_parts=()):
    export_id = re.search(r"[0-9]{9}(?=\(|（|$)", path.parent.name)[0]
    file_id = f"{export_id}_{path.stem}"
    version = fingerprint(path)
    table = "suspension" if path.stem == "LIQ_SUSPENSION" else "daily"
    date_field = "Suspdate" if table == "suspension" else "Trddt"
    market_field = "MarketType" if table == "suspension" else "Markettype"
    size, volume_flags = 0, Counter()
    dates, codes, totals, part_names = set(), set(), {}, []
    markets, status = Counter(), Counter()
    batches = (pd.read_parquet(part).sort_values("source_row").drop(columns=["source_file", "source_row"])
               for part in staged_parts) if staged_parts else frames(path)
    for chunk, batch in enumerate(batches):
        size += len(batch)
        for name in batch:
            stats = field_totals(batch[name], name)
            if name not in totals:
                totals[name] = stats
            else:
                accumulate(totals[name], stats)
        dates.update(batch[date_field].dropna().unique())
        codes.update(batch["Stkcd"].dropna().unique())
        market_codes = integer_codes(batch[market_field])
        markets.update(market_codes.value_counts().to_dict())
        row_key_invalid = (~batch["Stkcd"].str.fullmatch(r"[0-9]{6}", na=False) |
                           pd.to_datetime(batch[date_field], format="%Y-%m-%d", errors="coerce").isna() |
                           ~market_codes.isin(["1", "2", "4", "8", "16", "32", "64"]))
        volume_flags["invalid_key_rows"] += int(row_key_invalid.sum())
        if table == "daily":
            status.update(integer_codes(batch["Trdsta"]).value_counts().to_dict())
            high, low, opening, close = (pd.to_numeric(batch[f], errors="coerce") for f in
                                          ("Hiprc", "Loprc", "Opnprc", "Clsprc"))
            volume_flags["ohlc_outside_range"] += int(((high < low) | (opening < low) | (opening > high) |
                                                       (close < low) | (close > high)).sum())
            volume_flags["zero_volume"] += int(pd.to_numeric(batch["Dnshrtrd"], errors="coerce").eq(0).sum())
        # 源值列保持字符串，原字段与文件/行号可追溯。非法键仍入档，另作异常。
        year = batch[date_field].str[:4].where(~row_key_invalid, "invalid")
        batch = batch.assign(source_file=file_id, source_row=np.arange(size - len(batch) + 1, size + 1))
        for partition, block in batch.groupby(year, dropna=False):
            folder = stage / table / f"year={partition}"
            folder.mkdir(parents=True, exist_ok=True)
            part = folder / f"{file_id}_{chunk:03d}.parquet"
            block.to_parquet(part, index=False)
            part_names.append(part.relative_to(stage).as_posix())
    if fingerprint(path) != version:
        raise ValueError(f"输入在运行期间发生变化：{file_id}")
    print(f"{file_id}: rows={size}, range={min(dates)}..{max(dates)}, markets={dict(markets)}", flush=True)
    manifest = {"source_file": file_id, "source_path": path.relative_to(ROOT).as_posix(), "export_id": export_id,
                "table": table, "bytes": version[0], "mtime_ns": version[1], "sha256": version[2],
                "rows": size, "date_from": min(dates), "date_to": max(dates), "distinct_days": len(dates),
                "distinct_codes": len(codes), "fields": "|".join(totals), "field_count": len(totals),
                "market_rows": json.dumps(markets, sort_keys=True), "status_rows": json.dumps(status, sort_keys=True),
                "export_split_size": size == 1_000_000, **volume_flags}
    diagnostics = [dict(source_file=file_id, field=name, missing=size - val["non_null"],
                        expected_type=("code" if name == "Stkcd" else "date" if name in {"Trddt", "Capchgdt", "Suspdate"}
                                       else "Y/N" if name in {"AllDay", "ST"} else "numeric"), **val)
                   for name, val in totals.items()]
    return manifest, diagnostics, part_names


def stage_sources(run, file_type, repartition):
    path = OUT / run / "source_partitions"
    path.mkdir(parents=True, exist_ok=True)
    inputs = [file for file in inventory() if file.suffix.lower() == f".{file_type}"]
    if repartition:
        # 恢复旧版数字键分区时，使用源值暂存的每一行并复核原文件哈希。
        old = pd.read_csv(OUT / run / "file_manifest_xlsx.csv", dtype=str)
        names = json.loads((OUT / run / "partition_index_xlsx.json").read_text(encoding="utf-8"))
        items = []
        for file in inputs:
            info, = old.loc[old.source_path.eq(file.relative_to(ROOT).as_posix())].itertuples(index=False)
            parts = sorted(path / n for n in names if n.split("/")[2].startswith(f"{info.source_file}_"))
            if not parts or any(part.parent.name != "year=invalid" for part in parts) or fingerprint(file)[2] != info.sha256:
                raise ValueError(f"旧暂存未满足单分区恢复前提：{info.source_file}")
            item = stage_file(file, path, parts)
            if item[0]["rows"] != int(info.rows):
                raise ValueError(f"重新分区行数改变：{info.source_file}")
            items.append(item)
    else:
        items = [stage_file(file, path) for file in inputs]
    summary = [row for row, _, _ in items]
    pd.DataFrame(summary).to_csv(OUT / run / f"file_manifest_{file_type}.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([row for _, diagnostics, _ in items for row in diagnostics]).to_csv(
        OUT / run / f"field_audit_{file_type}.csv", index=False, encoding="utf-8-sig")
    (OUT / run / f"partition_index_{file_type}.json").write_text(
        json.dumps([part for _, _, parts in items for part in parts]), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("format", choices=["csv", "xlsx"])
    parser.add_argument("--repartition-xlsx", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9A-Za-z_-]+", args.run):
        parser.error("运行标识只接受字母、数字、连字符与下划线")
    if args.repartition_xlsx and args.format != "xlsx":
        parser.error("仅旧版 Excel 暂存需要恢复分区")
    stage_sources(args.run, args.format, args.repartition_xlsx)


if __name__ == "__main__":
    main()
