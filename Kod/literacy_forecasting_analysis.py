# Comparative Literacy Rate Forecasting
# Countries: Pakistan, El Salvador, Brazil, Türkiye
# Models: ARIMA, Prophet, Naive Persistence
# Validation: Expanding-window rolling backtesting
# Metrics: MAE, MSE, RMSE, DTW

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from dtaidistance import dtw


# ------------------------------------------------------------
# 1. DATASET
# ------------------------------------------------------------

years = list(range(2006, 2022))

data = pd.DataFrame({
    "Year": years,
    "Pakistan": [
        54.15, 52.14, 55.53, 54.89, 55.38, 54.74, 56.76, 55.59,
        56.98, 57.70, 58.41, 59.13, 57.01, 58.00, 58.43, 58.86
    ],
    "El Salvador": [
        83.56, 82.03, 83.95, 84.10, 84.49, 85.49, 85.46, 86.77,
        87.41, 87.97, 88.14, 88.48, 89.01, 89.14, 89.98, 89.06
    ],
    "Brazil": [
        89.62, 90.01, 90.04, 90.30, 90.38, 91.41, 91.34, 91.48,
        91.73, 92.05, 92.81, 93.08, 93.23, 93.89, 94.74, 94.77
    ],
    "Türkiye": [
        88.12, 88.66, 89.74, 90.82, 92.66, 94.11, 94.92, 95.26,
        95.44, 95.60, 95.86, 96.15, 96.45, 96.74, 97.00, 97.26
    ]
})

countries = ["Pakistan", "El Salvador", "Brazil", "Türkiye"]

# Interpolated target years are excluded from scoring when they occur as test years.
excluded_test_years = {
    "Pakistan": {2016, 2020},
    "El Salvador": set(),
    "Brazil": set(),
    "Türkiye": {2018, 2020}
}

# ARIMA specifications used in the study workflow
arima_specs = {
    "Pakistan": ((1, 1, 0), "t"),
    "El Salvador": ((1, 1, 0), "t"),
    "Brazil": ((0, 1, 0), "t"),
    "Türkiye": ((1, 1, 0), "t")
}


# ------------------------------------------------------------
# 2. MODEL FUNCTIONS
# ------------------------------------------------------------

def arima_one_step(train_values, country):
    order, trend = arima_specs[country]
    model = ARIMA(np.asarray(train_values, dtype=float), order=order, trend=trend)
    fit = model.fit()
    return float(fit.forecast(steps=1)[0])


def prophet_one_step(train_years, train_values, target_year):
    train_df = pd.DataFrame({
        "ds": pd.to_datetime([f"{int(y)}-01-01" for y in train_years]),
        "y": np.asarray(train_values, dtype=float)
    })

    model = Prophet(
        growth="linear",
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False
    )
    model.fit(train_df)

    future = pd.DataFrame({
        "ds": pd.to_datetime([f"{int(target_year)}-01-01"])
    })

    forecast = model.predict(future)
    return float(forecast["yhat"].iloc[0])


def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mse = mean_squared_error(actual, predicted)

    return {
        "MAE": mean_absolute_error(actual, predicted),
        "MSE": mse,
        "RMSE": math.sqrt(mse),
        "DTW": float(dtw.distance(actual, predicted))
    }


# ------------------------------------------------------------
# 3. EXPANDING-WINDOW ROLLING BACKTESTING
# ------------------------------------------------------------

rolling_test_years = [2016, 2017, 2018, 2019, 2020, 2021]
rolling_results = []

for country in countries:
    actual = []
    predictions = {
        "Naive Persistence": [],
        "ARIMA": [],
        "Prophet": []
    }

    for test_year in rolling_test_years:
        test_index = data.index[data["Year"] == test_year][0]

        train_years = data.loc[:test_index - 1, "Year"].to_numpy()
        train_values = data.loc[:test_index - 1, country].to_numpy(dtype=float)
        y_true = float(data.loc[test_index, country])

        naive_pred = float(train_values[-1])
        arima_pred = arima_one_step(train_values, country)
        prophet_pred = prophet_one_step(
            train_years,
            train_values,
            test_year
        )

        if test_year not in excluded_test_years[country]:
            actual.append(y_true)
            predictions["Naive Persistence"].append(naive_pred)
            predictions["ARIMA"].append(arima_pred)
            predictions["Prophet"].append(prophet_pred)

    for model_name, predicted in predictions.items():
        metrics = calculate_metrics(actual, predicted)

        rolling_results.append({
            "Country": country,
            "Model": model_name,
            "Evaluated_Test_Points": len(actual),
            **metrics
        })

rolling_df = pd.DataFrame(rolling_results)

print("\nROLLING BACKTESTING RESULTS")
print(rolling_df.round(3).to_string(index=False))

rolling_df.to_csv("rolling_backtesting_results.csv", index=False)


# ------------------------------------------------------------
# 4. FINAL MODEL SELECTION
#    Naive is baseline only.
#    Selection is between ARIMA and Prophet using lowest MAE.
# ------------------------------------------------------------

selection = []

for country in countries:
    subset = rolling_df[
        (rolling_df["Country"] == country) &
        (rolling_df["Model"].isin(["ARIMA", "Prophet"]))
    ].copy()

    best = subset.sort_values("MAE").iloc[0]

    selection.append({
        "Country": country,
        "Selected_Model": best["Model"],
        "MAE": best["MAE"]
    })

selection_df = pd.DataFrame(selection)

print("\nFINAL MODEL SELECTION")
print(selection_df.round(3).to_string(index=False))

selection_df.to_csv("final_model_selection.csv", index=False)


# ------------------------------------------------------------
# 5. FINAL FORECASTS: 2022–2028
# ------------------------------------------------------------

future_years = np.arange(2022, 2029)
forecast_results = pd.DataFrame({"Year": future_years})

for country in countries:
    selected_model = selection_df.loc[
        selection_df["Country"] == country,
        "Selected_Model"
    ].iloc[0]

    observed_values = data[country].to_numpy(dtype=float)

    if selected_model == "ARIMA":
        order, trend = arima_specs[country]

        model = ARIMA(
            observed_values,
            order=order,
            trend=trend
        )

        fit = model.fit()
        forecasts = np.asarray(
            fit.forecast(steps=len(future_years)),
            dtype=float
        )

    else:
        prophet_df = pd.DataFrame({
            "ds": pd.to_datetime(data["Year"].astype(str) + "-01-01"),
            "y": observed_values
        })

        model = Prophet(
            growth="linear",
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False
        )

        model.fit(prophet_df)

        future_df = pd.DataFrame({
            "ds": pd.to_datetime(
                [f"{int(y)}-01-01" for y in future_years]
            )
        })

        forecasts = model.predict(future_df)["yhat"].to_numpy(dtype=float)

    forecast_results[country] = forecasts

print("\nFINAL FORECASTS (2022–2028)")
print(forecast_results.round(3).to_string(index=False))

forecast_results.to_csv("final_forecasts_2022_2028.csv", index=False)


# ------------------------------------------------------------
# 6. FOCAL FORECAST TABLE: 2026–2028
# ------------------------------------------------------------

focus = forecast_results[
    forecast_results["Year"].isin([2026, 2027, 2028])
].copy()

print("\nFOCAL FORECASTS (2026–2028)")
print(focus.round(3).to_string(index=False))

focus.to_csv("final_forecasts_2026_2028.csv", index=False)


# ------------------------------------------------------------
# 7. FIGURES
# ------------------------------------------------------------

colors = {
    "Pakistan": "#7A3EB1",
    "El Salvador": "#2A9D8F",
    "Brazil": "#F4A261",
    "Türkiye": "#8A9A5B"
}

markers = {
    "Pakistan": "o",
    "El Salvador": "s",
    "Brazil": "^",
    "Türkiye": "D"
}

# Historical comparison figure
plt.figure(figsize=(11, 6.2))

for country in countries:
    plt.plot(
        data["Year"],
        data[country],
        color=colors[country],
        marker=markers[country],
        linewidth=2,
        markersize=5,
        label=country
    )

plt.title("Literacy Rate Trends in Selected Countries (2006–2021)")
plt.xlabel("Year")
plt.ylabel("Literacy Rate (%)")
plt.xticks(range(2006, 2022), rotation=45)
plt.grid(True, alpha=0.20)
plt.legend(frameon=False)
plt.tight_layout()
plt.savefig(
    "literacy_rate_trends_2006_2021.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()


# Country-specific observed + forecast figures
for country in countries:
    observed = data[country].to_numpy(dtype=float)
    forecasted = forecast_results[country].to_numpy(dtype=float)

    plt.figure(figsize=(11, 6.2))

    plt.plot(
        data["Year"],
        observed,
        color=colors[country],
        marker=markers[country],
        linestyle="-",
        linewidth=2.1,
        markersize=5,
        label="Observed Values"
    )

    plt.plot(
        [2021] + list(future_years),
        [observed[-1]] + list(forecasted),
        color=colors[country],
        marker=markers[country],
        linestyle=(0, (7, 4)),
        linewidth=2.1,
        markersize=5,
        label="Forecasted Values"
    )

    plt.axvline(
        2021.5,
        linestyle="--",
        linewidth=1.2,
        alpha=0.55
    )

    plt.title(
        f"Observed and Forecasted Literacy Rates for {country} (2006–2028)"
    )
    plt.xlabel("Year")
    plt.ylabel("Literacy Rate (%)")
    plt.xticks(range(2006, 2029), rotation=45)
    plt.grid(True, alpha=0.20)
    plt.legend(frameon=False)
    plt.tight_layout()

    safe_name = (
        country.lower()
        .replace(" ", "_")
        .replace("ü", "u")
        .replace("ı", "i")
    )

    plt.savefig(
        f"{safe_name}_observed_forecast_2006_2028.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

print("\nAnalysis completed successfully.")
