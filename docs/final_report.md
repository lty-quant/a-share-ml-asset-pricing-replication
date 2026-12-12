# V1 最终研究摘要 / Final Research Summary

**Completed: 2026-12-13 · V1 frozen**

## Research question and design

A partial replication and extension of Leippold, Wang & Zhou (2022), *Machine Learning in the Chinese Stock Market* ([DOI](https://doi.org/10.1016/j.jfineco.2021.08.017)). The study evaluates whether nonlinear machine-learning models improve next-month A-share excess-return predictions over linear baselines, whether liquidity characteristics add predictive information, how prediction performance varies by market capitalization and period, and whether predictions support portfolio economic value.

The frozen study uses 19 characteristic proxies, seven model families, 15 model-feature configurations, 15 annual out-of-sample folds and 225 model-year fits. The evaluation window is January 2012 to June 2026 (174 months). Features and eligibility rules are tied to historical signal dates, and labels are retained as missing when return evidence cannot be verified. Hyperparameters are selected by validation MSE within expanding-window training and a rolling 36-month validation window.

## Final findings

| Hypothesis | V1 conclusion |
|---|---|
| H1 — Nonlinear model advantage | The evidence does not support a general advantage over OLS in the frozen specification. |
| H2 — Incremental liquidity information | F3 versus F2 improves pooled OOS R² for all seven model families; only OLS and Ridge pass the Holm-adjusted 5% threshold within the 19 registered comparisons. |
| H3 — Liquidity and size | The smallest market-cap tercile has the largest F3–F2 OOS R² increment for each model family. Descriptive evidence, not a separate significance test. |
| H4 — Post-paper period | OOS R² improves relative to the paper-comparable period for all configurations; historical improvement does not guarantee future predictive power. |
| H5 — Economic value | Benchmark coverage is complete, but incomplete constituent holding-period returns prevent a reliable full-window strategy performance comparison. No claim of benchmark outperformance is supported. |
| H6 — Size heterogeneity | The tree models have better OOS R² in the smaller 30% capitalization group than in the remaining 70%, partially matching the reference-paper pattern, but remain behind OLS in the matched comparisons. This is a descriptive extension approved after inspection of the main OOS results. |

## 中文结论

V1 的预测与统计推断、十分组组合及交易成本分析、市值异质性与跨时期对照均已完成。线性模型在本项目的特征和参数口径下具有较强的相对表现；流动性特征的增量预测价值获得部分统计支持。树模型在小市值组中的表现相对更好，但不能据此宣称其优于线性模型。组合收益存在缺口，不能将预测能力直接等同于经济价值。

## Limitations

- The reference paper uses 1,160 inputs including macro interactions and industry indicators; this study uses 19 available characteristic proxies. RF considers all available features at each split; GBRT uses squared-error loss rather than the reference paper's Huber-loss configuration. Parameter grids also differ.
- Financial announcement provenance and availability are conditional on the source evidence; historical status, suspension valuation, delisting recovery and the risk-free-rate publication proxy retain limitations.
- Training-set MSE, training Rank IC and fitted estimators were not persisted. Overfitting and model-specific explanations cannot be established from OOS metrics alone.
- Portfolio results are monthly statistical holdings evaluations, not an order-level executable backtest. Missing returns are not silently imputed and discontinuous return segments are not stitched together into a full-window NAV.
- Subgroup and period comparisons are descriptive. No causal or future-return guarantee is implied.

## Release boundary

All four research batches and the final local report/reproducibility package passed the project's documented acceptance process. The private package supports rebuilding the report and figures from retained aggregate inputs. Those tables, figures and archives are not redistributed here because public redistribution rights have not been established. This public repository preserves the core pipeline and synthetic tests; it is not a self-contained reproduction of the real-market results.

V2 has not been started.
