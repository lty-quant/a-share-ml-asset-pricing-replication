# A股收益预测与机器学习资产定价研究（论文复现）

**English title:** A-Share Return Prediction and Machine Learning Asset Pricing: A Paper Replication Study

> **V1 completed · 2026-12-13** | Public research-code release | [Final research summary](docs/final_report.md)

本项目以 Leippold, Wang & Zhou (2022), [Machine Learning in the Chinese Stock Market](https://doi.org/10.1016/j.jfineco.2021.08.017) 为参考，围绕沪深 A 股月度超额收益预测，构建历史可投资股票池，比较线性与非线性模型，并检验流动性特征、样本外预测及组合经济价值。项目为部分复现与扩展，而非对原论文的逐项精确复制。

## 研究流程

| 阶段 | 方法 |
|---|---|
| 数据与股票池 | 历史证券名录、上市年限、ST/停复牌状态、退市前观测、PIT 对齐 |
| 特征与标签 | 19 项特征代理，F1/F2/F3 嵌套特征集，次月超额收益 |
| 模型训练 | OLS、Ridge、Lasso、Huber、PLS、Random Forest、GBRT；15 组配置 |
| 时间验证 | 扩展训练窗、固定 36 个月验证窗、逐年样本外预测；225 个模型年度折 |
| 模型评价 | OOS R²、MSE、MAE、IC、Rank IC；Newey–West HAC 与 Holm 校正 |
| 组合与稳健性 | 十分组、等权/市值加权、换手与五档交易成本、市值异质性、分期对照 |

## V1 研究结论

- 样本外测试期为 2012-01 至 2026-06，共 174 个收益月。
- 当前特征空间与冻结模型配置下，证据不支持复杂模型普遍优于 OLS。
- 流动性代理对部分线性模型提供显著增量预测信息；市值分组结果显示小市值组的增量更突出，但属于描述性证据。
- 后论文时期预测指标整体改善，不能据此推断未来表现。
- 组合核算和沪深 300 全收益基准已完成；由于部分持仓期收益无法核实，证据不足以判断全期经济价值，不能宣称策略跑赢指数。

完整的研究问题、结果解释与限制见 [V1 最终研究摘要](docs/final_report.md)。

## 项目状态

截至 2026-12-13，V1 的数据、建模、统计推断、组合、稳健性分析以及最终报告和本地复现交付均已完成并通过项目验收。V1 已冻结；V2 尚未启动。结项不等同于所有研究假设均获得支持。

## 快速开始

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

单元测试使用合成样例，验证核心研究逻辑。完整实证运行需要合法取得原始数据及本地审计输入，详见 [数据要求](docs/data_requirements.md) 和 [复现说明](docs/reproducibility.md)。

## 项目文档

- [研究设计](docs/research_design.md)
- [研究方法](docs/methodology.md)
- [数据要求](docs/data_requirements.md)
- [复现说明](docs/reproducibility.md)
- [最终研究摘要](docs/final_report.md)
- [状态及局限](docs/status_and_limitations.md)

## Publication scope and license

This is a curated public source-code release of the completed V1 study, not a mirror of the private research workspace. It contains the core empirical pipeline, configuration, synthetic tests and documentation. The original licensed datasets, proprietary factor library, observation-level outputs, fitted model artifacts, internal reports and final local reproducibility archive are not distributed. The public summary reports research interpretations rather than redistributing data tables.

The MIT license applies to the original code only, not to third-party papers or licensed datasets. Full empirical reproduction requires independently licensed inputs.

AI tools were used for research exploration, coding, debugging and documentation; research decisions, methodological checks and result verification remain central to the workflow.

For research and education; not investment advice.
