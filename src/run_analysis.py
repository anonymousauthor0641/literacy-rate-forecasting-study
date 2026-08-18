from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
from dtaidistance import dtw

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results_generated"
FIGURES = ROOT / "figures_generated"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

with open(Path(__file__).with_name("config.json"), encoding="utf-8") as f:
    CFG = json.load(f)

df = pd.read_csv(DATA / "literacy_rates_completed_2006_2021.csv")
countries = ["Pakistan", "El Salvador", "Brazil", "Türkiye"]

colors = {
    "Pakistan": "#7A3EB1",
    "El Salvador": "#2A9D8F",
    "Brazil": "#F4A261",
    "Türkiye": "#8A9A5B",
}
markers = {"Pakistan": "o", "El Salvador": "s", "Brazil": "^", "Türkiye": "D"}

def fit_predict_arima(train_values, country):
    spec = CFG["arima_models"][country]
    order = tuple(spec["order"])
    trend = spec["trend"]
    model = ARIMA(np.asarray(train_values, dtype=float), order=order, trend=trend)
    fit = model.fit()
    return float(fit.forecast(steps=1)[0])

def fit_predict_prophet(train_years, train_values, target_year):
    train = pd.DataFrame({
        "ds": pd.to_datetime([f"{int(y)}-01-01" for y in train_years]),
        "y": np.asarray(train_values, dtype=float)
    })
    model = Prophet(
        growth="linear",
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False
    )
    model.fit(train)
    future = pd.DataFrame({"ds": pd.to_datetime([f"{int(target_year)}-01-01"])})
    pred = model.predict(future)
    return float(pred["yhat"].iloc[0])

def metric_row(actual, pred):
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mse = mean_squared_error(actual, pred)
    return {
        "MAE": mean_absolute_error(actual, pred),
        "MSE": mse,
        "RMSE": math.sqrt(mse),
        "DTW": float(dtw.distance(actual, pred))
    }

# -----------------------------
# Rolling backtesting
# -----------------------------
rolling_rows = []
years = df["Year"].astype(int).tolist()

for country in countries:
    preds = {"Naive Persistence": [], "ARIMA": [], "Prophet": []}
    actual = []
    evaluated_years = []

    excluded = set(CFG["excluded_interpolated_test_years"][country])

    for test_year in CFG["rolling_test_years"]:
        idx = years.index(test_year)
        train_years = df["Year"].iloc[:idx].to_numpy()
        train_values = df[country].iloc[:idx].to_numpy()
        y_true = float(df.loc[df["Year"] == test_year, country].iloc[0])

        naive_pred = float(train_values[-1])
        arima_pred = fit_predict_arima(train_values, country)
        prophet_pred = fit_predict_prophet(train_years, train_values, test_year)

        # Interpolated target years remain in the time series but are excluded from metric scoring.
        if test_year not in excluded:
            evaluated_years.append(test_year)
            actual.append(y_true)
            preds["Naive Persistence"].append(naive_pred)
            preds["ARIMA"].append(arima_pred)
            preds["Prophet"].append(prophet_pred)

    for model_name, p in preds.items():
        m = metric_row(actual, p)
        rolling_rows.append({
            "Country": country,
            "Model": model_name,
            "Evaluated Test Points": len(actual),
            **m
        })

rolling = pd.DataFrame(rolling_rows)
rolling.to_csv(RESULTS / "rolling_backtesting_recomputed.csv", index=False)

# -----------------------------
# Final model selection by MAE (ARIMA vs Prophet only)
# -----------------------------
selection_rows = []
for country in countries:
    subset = rolling[(rolling["Country"] == country) & (rolling["Model"].isin(["ARIMA", "Prophet"]))]
    best = subset.sort_values("MAE").iloc[0]
    selection_rows.append({
        "Country": country,
        "Selected Final Model": best["Model"],
        "Rolling MAE": best["MAE"]
    })
selection = pd.DataFrame(selection_rows)
selection.to_csv(RESULTS / "final_model_selection_recomputed.csv", index=False)

# -----------------------------
# Final forecasts 2022–2028
# -----------------------------
future_years = np.arange(CFG["forecast_period"][0], CFG["forecast_period"][1] + 1)
forecast_table = pd.DataFrame({"Year": future_years})

for country in countries:
    final_model = selection.loc[selection["Country"] == country, "Selected Final Model"].iloc[0]
    y = df[country].to_numpy(dtype=float)

    if final_model == "ARIMA":
        spec = CFG["arima_models"][country]
        fit = ARIMA(y, order=tuple(spec["order"]), trend=spec["trend"]).fit()
        fc = np.asarray(fit.forecast(steps=len(future_years)), dtype=float)
    else:
        train = pd.DataFrame({
            "ds": pd.to_datetime(df["Year"].astype(str) + "-01-01"),
            "y": y
        })
        model = Prophet(
            growth="linear",
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False
        )
        model.fit(train)
        future = pd.DataFrame({"ds": pd.to_datetime([f"{int(y)}-01-01" for y in future_years])})
        fc = model.predict(future)["yhat"].to_numpy(dtype=float)

    forecast_table[country] = fc

    # Country figure
    fig, ax = plt.subplots(figsize=(11, 6.2))
    color = colors[country]
    marker = markers[country]
    ax.plot(df["Year"], df[country], color=color, linestyle="-", linewidth=2.1,
            marker=marker, markersize=5, label="Observed Values")
    ax.plot(
        np.concatenate(([2021], future_years)),
        np.concatenate(([float(df[country].iloc[-1])], fc)),
        color=color, linestyle=(0, (7, 4)), linewidth=2.1,
        marker=marker, markersize=5, label="Forecasted Values"
    )
    ax.axvline(2021.5, linestyle="--", linewidth=1.2, alpha=0.55)
    ax.set_title(f"Observed and Forecasted Literacy Rates for {country} (2006–2028)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Literacy Rate (%)")
    ax.set_xticks(np.arange(2006, 2029))
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, alpha=0.20)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    safe = country.replace(" ", "_").replace("ü", "u").replace("ı", "i")
    fig.savefig(FIGURES / f"{safe}_observed_forecast_2006_2028.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

forecast_table.to_csv(RESULTS / "final_forecasts_2022_2028_recomputed.csv", index=False)

# General observed-trend figure
fig, ax = plt.subplots(figsize=(11, 6.2))
for country in countries:
    ax.plot(df["Year"], df[country], linewidth=2.0, marker=markers[country],
            markersize=5, color=colors[country], label=country)
ax.set_title("Literacy Rate Trends in Selected Countries (2006–2021)")
ax.set_xlabel("Year")
ax.set_ylabel("Literacy Rate (%)")
ax.set_xticks(np.arange(2006, 2022))
ax.tick_params(axis="x", rotation=45)
ax.grid(True, alpha=0.20)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIGURES / "literacy_rate_trends_2006_2021.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Focal-year comparison figure
focus = forecast_table[forecast_table["Year"].isin(CFG["focal_forecast_years"])]
fig, ax = plt.subplots(figsize=(9, 5.8))
for country in countries:
    ax.plot(focus["Year"], focus[country], marker=markers[country], linewidth=2.1,
            markersize=6, color=colors[country], label=country)
ax.set_title("Comparative Literacy Rate Forecasts (2026–2028)")
ax.set_xlabel("Year")
ax.set_ylabel("Literacy Rate (%)")
ax.set_xticks(CFG["focal_forecast_years"])
ax.grid(True, alpha=0.20)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIGURES / "comparative_forecasts_2026_2028.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("Analysis completed.")
print("Generated results:", RESULTS)
print("Generated figures:", FIGURES)
