# Project Status and Limitations

**Status date: 2026-12-12**

## Progress

- Historical data availability, point-in-time universe reconstruction and exploratory data analysis: completed and independently reviewed.
- Feature/label engineering, temporal validation, model training and OOS evaluation: completed and independently reviewed.
- Monthly portfolio evaluation: formal run completed with a 174-month CSI 300 total-return benchmark series; local consistency checks passed. Independent review is pending.
- Robustness, market-cap heterogeneity and reference-paper comparison: formal run and local checks completed. Independent review is pending.
- Final consolidated research report: not yet completed.

## Interpretation limits

1. **Incomplete stock-month labels.** Some holding-period returns remain unavailable because delisting recovery, suspension valuation or adjustment-chain evidence is insufficient. These labels are not imputed.
2. **Portfolio coverage.** Because some constituent returns are unavailable, certain decile portfolios do not have a continuous full-window return path. Do not report full-window annualized performance or Sharpe for a strategy with gaps.
3. **Benchmark distinction.** The CSI 300 total-return benchmark has a complete endpoint series, but that does not make the strategy portfolios complete and does not imply strategy outperformance.
4. **Feature proxies.** Some liquidity fields are conceptually related to the reference paper but are not exact one-to-one replications of its variables.
5. **Model specification differences.** The available feature dimensions, GBRT loss configuration and RF feature-sampling choices differ from the reference paper. The project is therefore described as a structured replication and extension, not an exact reproduction.
6. **Subgroup findings.** Market-cap subgroup comparisons are descriptive/exploratory unless explicitly covered by the prespecified inferential protocol. They should not be interpreted as causal effects.

## Preliminary research interpretation

The current subgroup analysis does not reproduce a general tree-model advantage over linear models in the local sample. Liquidity-feature increments vary across market-cap groups. These are project findings from the current local run and remain subject to the independent review process; no observation-level outputs are distributed here.