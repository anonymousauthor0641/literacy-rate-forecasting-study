# Comparative Forecasting of Literacy Rates Across Human Development Levels

This repository contains the dataset, reported results, figures, and reproducible Python workflow for a comparative time-series study of literacy rates in four countries representing different 2023 Human Development Index (HDI) categories.

## Study design

- **Pakistan** — Low Human Development
- **El Salvador** — Medium Human Development
- **Brazil** — High Human Development
- **Türkiye** — Very High Human Development

HDI is used **only for country selection/classification** and is **not included as a predictor** in the forecasting models.

The dependent variable is the annual **Literacy Rate (%)**. Each country is modeled as a separate annual time series.

## Analysis period

- Observed analysis period: **2006–2021**
- Forecast period: **2022–2028**
- Main forecast years emphasized in the manuscript: **2026, 2027, 2028**

## Missing-value treatment

Missing observations located between two observed values were completed using linear interpolation.

- Pakistan: 2015, 2016, 2020
- Türkiye: 2008, 2018, 2020
- El Salvador: no missing observations
- Brazil: no missing observations

The interpolation details are provided in `data/interpolation_log.csv`.

## Forecasting models

Two forecasting models are compared:

1. **ARIMA**
2. **Prophet**

A **Naive Persistence Baseline** is used only as a reference benchmark.

## Expanding-window rolling backtesting

Six one-step-ahead rolling evaluations are performed:

- 2006–2015 → 2016
- 2006–2016 → 2017
- 2006–2017 → 2018
- 2006–2018 → 2019
- 2006–2019 → 2020
- 2006–2020 → 2021

Interpolated target years remain in the time series to preserve continuity, but they are excluded from metric scoring when they occur as test targets.

Accordingly:
- Pakistan: 4 real observed test points are scored
- El Salvador: 6 test points are scored
- Brazil: 6 test points are scored
- Türkiye: 4 real observed test points are scored

## Performance metrics

- MAE — Mean Absolute Error
- MSE — Mean Squared Error
- RMSE — Root Mean Squared Error
- DTW — Dynamic Time Warping

Lower values indicate lower forecasting error/distance.

## Final model-selection rule

The Naive Persistence model is retained as a baseline only.  
The final forecasting model for each country is selected between **ARIMA and Prophet** using the **lowest rolling-backtesting MAE**.

Reported final selections:

| Country | Final model | Rolling MAE |
|---|---:|---:|
| Pakistan | Prophet | 0.996 |
| El Salvador | ARIMA | 0.472 |
| Brazil | Prophet | 0.318 |
| Türkiye | Prophet | 0.064 |

## Reported forecasts

| Country | 2026 | 2027 | 2028 |
|---|---:|---:|---:|
| Pakistan | 60.275 | 60.542 | 60.808 |
| El Salvador | 92.410 | 92.249 | 93.277 |
| Brazil | 97.190 | 97.651 | 98.111 |
| Türkiye | 98.660 | 98.937 | 99.214 |

The complete 2022–2028 forecast series is available in `results/final_forecasts_2022_2028_reported.csv`.

## Repository structure

```text
literacy_forecasting_github/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── hdi_country_selection_2023.csv
│   ├── interpolation_log.csv
│   ├── literacy_rates_observed_2006_2021.csv
│   └── literacy_rates_completed_2006_2021.csv
├── results/
│   ├── rolling_backtesting_reported.csv
│   ├── final_model_selection_reported.csv
│   ├── final_forecasts_2022_2028_reported.csv
│   └── comparison_2021_2028_reported.csv
├── figures/
│   └── manuscript figures
└── src/
    ├── config.json
    └── run_analysis.py
```

## Reproducing the analysis

### 1. Create/activate a Python environment

Python 3.10+ is recommended.

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Run the complete workflow

```bash
python src/run_analysis.py
```

The script creates:

- `results_generated/rolling_backtesting_recomputed.csv`
- `results_generated/final_model_selection_recomputed.csv`
- `results_generated/final_forecasts_2022_2028_recomputed.csv`
- `figures_generated/` with the observed/forecast and comparison figures

## ARIMA specifications used in the reproducibility script

The ARIMA structures that reproduce the reported ARIMA rolling-error values are stored in `src/config.json`:

- Pakistan: ARIMA(1,1,0) with drift
- El Salvador: ARIMA(1,1,0) with drift
- Brazil: ARIMA(0,1,0) with drift
- Türkiye: ARIMA(1,1,0) with drift

## Software

The workflow uses Python with NumPy, Pandas, Statsmodels, Prophet, Scikit-learn, dtaidistance, and Matplotlib.

## Data-source note

The repository contains the exact analysis tables used in the manuscript. Full bibliographic citations for the original public literacy-rate and HDI sources should match the references reported in the manuscript.

## Reproducibility note

Small numerical differences can occur across operating systems or library versions, particularly for Prophet optimization. The `results/` folder therefore preserves the values reported in the manuscript, while `src/run_analysis.py` provides the complete recomputation workflow.
