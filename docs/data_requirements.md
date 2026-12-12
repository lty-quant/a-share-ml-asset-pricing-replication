# Data Requirements

No market data are distributed in this repository. Obtain all required data through valid institutional or personal licenses before running the empirical pipeline.

## Main local inputs

The current implementation expects the following inputs under the repository's local data directory:

1. **Adjusted price panel:** a pandas DataFrame stored as daily_adj_close_post_20260630.pkl, with a DatetimeIndex and security-code columns.
2. **Factor dictionary:** a mapping stored as descriptors.pkl; each factor is a pandas Series indexed by (date, asset).
3. **Daily trading exports:** CSMAR-style daily files matching TRD_Dalyr*.csv or TRD_Dalyr*.xlsx, stored one directory below data.
4. **Suspension exports:** files matching LIQ_SUSPENSION.csv or .xlsx, with security, date, market and suspension-state fields.
5. **Risk-free-rate workbook:** BND_TreasYield.xlsx inside a folder whose name begins with 中债国债收益率情况表.
6. **External sample extracts:** place locally generated sample CSVs under data/external/samples/<sample-run-id>. Set PAPER_REPLICATION_SAMPLE_RUN to that folder name.
7. **CSI 300 benchmark:** for portfolio evaluation, provide a verified CSV with columns trade_date,close, containing the exact signal-date and holding-period endpoint dates. Specify whether the series is a total-return or price index.

## Data protection

Do not commit or upload CSMAR or other licensed raw exports; adjusted price panels or factor dictionaries; row-level stock-month panels, labels or feature matrices; OOS predictions, model checkpoints or portfolio weights; portfolio return tables, daily benchmark files or derived observation-level datasets; provider credentials, tokens or account configuration.

The .gitignore excludes the local data, outputs and logs directories and common data formats. Keep all licensed inputs outside Git.

## Version identifiers

The pipeline uses version identifiers to match audit manifests and calendar coverage files. Configure the local values before running:

- PAPER_REPLICATION_SAMPLE_RUN: folder name under data/external/samples/;
- PAPER_REPLICATION_CALENDAR_VERSION: suffix of outputs/data_audit/calendar_rf_coverage_<version>.csv;
- PAPER_REPLICATION_DATA_VERSION: local label used to identify the constructed feature/label version.

These variables identify local inputs; they do not grant access to any data source.