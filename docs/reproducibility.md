# Reproducibility

## Environment

The research pipeline was developed and tested with Python 3.12/3.13. The dependency ranges in requirements.txt are intended to provide a compatible environment.

## Unit tests

The repository includes unit tests built around synthetic examples. They cover historical listing and suspension-state classification; PIT timing and return-label availability; cross-sectional ranking and temporal folds; model configuration and validation selection; OOS metrics, HAC and Holm correction; portfolio weights, turnover, transaction costs and NAV gaps; market-cap subgroup assignment and common-sample validation.

Run:

    python -m pip install -r requirements.txt
    python -m pytest -q

These tests validate code logic. They do not reproduce the empirical results without the licensed input datasets.

## Pipeline order

The main workflow is organized around these modules: audit_existing_data, audit_csmar_history, reconcile_csmar_history, reconstruct_csmar_month_ends, build_pit_universe, eda_eligible_panel, build_monthly_labels, prepare_temporal_folds, train_oos_models, evaluate_oos_models, evaluate_monthly_portfolios, evaluate_size_robustness and evaluate_robustness.

Run each module with --help where available and check the required local input versions before starting a formal run. The project deliberately does not include raw data or saved result artifacts.