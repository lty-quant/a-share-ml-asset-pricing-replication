# Methodology Notes

## Point-in-time controls

Every feature and eligibility decision is tied to a signal date. Historical constituents are reconstructed rather than inferred from today's surviving universe. Listing age, ST and suspension status are not assumed to be normal when evidence is missing.

## Label construction

Monthly total returns are formed from verified endpoints and cross-checked against available daily return chains. Risk-free returns are aligned to information available before the signal date. If an endpoint, delisting recovery, suspension close or adjustment chain cannot be verified, the label remains unavailable with an explicit reason.

## Cross-sectional preprocessing

Feature ranks are calculated within each eligible signal-date cross-section. Missing-value imputation and scaling parameters are estimated within the training fold and then applied to validation or test observations. The test period is not used to choose transformations or hyperparameters.

## Model selection

The experiment matrix is frozen in configs/model_experiments.yaml. Candidate settings are selected within the validation period; annual OOS predictions are generated only after the corresponding training and validation information is available.

## Statistical inference

Pooled prediction metrics are supplemented by monthly IC/Rank IC. Prespecified loss-difference tests use Newey–West HAC standard errors. Holm adjustment controls the family-wise error rate for the registered comparisons. Exploratory subgroup results are labelled as descriptive/exploratory and are not promoted to confirmatory evidence.

## Portfolio accounting

Decile membership is determined from predictions before evaluating holding-period returns. Market-cap and equal weights are kept distinct. Transaction costs are evaluated under the registered cost grid. Missing holding-period returns are not replaced with zero or previous prices; incomplete paths are not stitched into full-window NAV statistics.