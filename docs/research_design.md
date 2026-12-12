# Research Design

## Research question

Can machine-learning models improve the out-of-sample prediction of monthly cross-sectional excess returns for Chinese A-shares, and do prediction gains translate into portfolio value?

The project is organized as a structured replication and extension of *Machine Learning in the Chinese Stock Market*. It does not claim a point-for-point reproduction where available data, feature definitions, or model specifications differ from the reference paper.

## Sample construction

- Reconstruct the investable universe at each historical signal date.
- Retain delisted securities for their observable historical periods.
- Apply listing-age, ST, suspension and data-availability rules using information available at the relevant date.
- Preserve observations whose future return cannot be verified, but mark the reason and exclude them from scoring rather than imputing unsupported returns.

## Features and labels

Features are organized into three nested groups:

- **F1:** core valuation, size and momentum characteristics.
- **F2:** F1 plus additional profitability, risk and reversal characteristics.
- **F3:** F2 plus liquidity and trading-activity proxies.

The accepted candidate feature set contains 19 fields subject to the project's data-availability and admissibility checks. The exact model matrix is recorded in configs/model_experiments.yaml.

The prediction target is the next-month stock excess return. Risk-free return, total-return endpoints and label availability are kept explicit.

## Models

Seven model families are compared: OLS, Ridge, Lasso, Huber, Partial Least Squares (PLS), Random Forest (RF), and Gradient-Boosted Regression Trees (GBRT). The frozen experiment matrix contains 15 model–feature configurations.

## Temporal validation

- Expanding training window.
- Fixed three-year validation window for model selection.
- Annual out-of-sample prediction.
- Imputation and scaling parameters are estimated using training observations only.
- Label availability dates are respected when constructing training and validation samples.

## Evaluation

Prediction metrics include pooled OOS R², MSE, MAE, monthly IC and Rank IC. Prespecified model comparisons use Newey–West HAC inference and Holm correction for multiple testing.

## Portfolio analysis

Predictions are sorted into ten cross-sectional portfolios. Equal-weighted and market-cap-weighted portfolios are considered, with transaction-cost scenarios and a separately identified CSI 300 total-return benchmark. Portfolio conclusions are conditional on the availability of verified holding-period returns; missing observations are not silently filled.