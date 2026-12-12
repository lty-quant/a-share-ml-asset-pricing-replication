# Project Status and Limitations

**Status date: 2026-12-13 — V1 completed and frozen.**

All four research batches and Task 12 have passed the project's documented acceptance process. The final local research report and reproducibility package are complete. V2 has not been initiated.

| Module | Status |
|---|---|
| Data availability, PIT universe and EDA | Completed |
| Feature/label engineering, temporal validation and model training | Completed |
| OOS evaluation and statistical inference | Completed |
| Monthly portfolio evaluation and CSI 300 total-return benchmark | Completed with coverage limitations |
| Robustness, size heterogeneity and reference-paper comparison | Completed |
| Final report and local reproducibility package | Completed; private inputs and outputs excluded from the public release |

## Interpretation limits

1. Some holding-period returns remain unavailable because delisting recovery, suspension valuation or adjustment-chain evidence is insufficient. These labels are not imputed.
2. Incomplete portfolio paths do not support full-window annualized performance or Sharpe; complete benchmark coverage does not remove strategy coverage gaps.
3. Some liquidity characteristics are proxies rather than exact reproductions of the reference paper's variables. Financial-information availability and historical status evidence retain limitations.
4. Feature dimensions, GBRT loss, RF feature sampling and grids differ from the reference paper.
5. H3/H4/H6 are descriptive, and H6 was approved after inspecting the main OOS results. Training-set fit metrics and fitted models were not saved.
6. V1 completion does not imply every hypothesis was supported.

See [final research summary](final_report.md) for the conclusions. No licensed input, row-level result or private reproducibility archive is distributed.
