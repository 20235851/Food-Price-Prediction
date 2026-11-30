
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/food_prices_long.csv"
REPORTS = ROOT / "reports"

REPORTS.mkdir(parents=True, exist_ok=True)


def evaluate(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(
        np.abs((actual - predicted) / actual)
    ) * 100

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE (%)": mape
    }


def main():

    print("Loading historical food prices...")

    df = pd.read_csv(DATA, parse_dates=["price_date"])

    rice = df[df["product_code"] == "rice"].copy()

    # Calculate monthly median across available markets.
    monthly = (
        rice.groupby("price_date")["price"]
        .median()
        .sort_index()
        .asfreq("MS")
    )

    if monthly.isna().any():
        monthly = monthly.interpolate(method="time")

    if len(monthly) < 60:
        raise ValueError("Insufficient historical data.")

    print("Historical observations:", len(monthly))
    print("Start:", monthly.index.min())
    print("End:", monthly.index.max())

    # Reserve the latest 24 months for testing.
    train = monthly.iloc[:-24]
    test = monthly.iloc[-24:]

    print("\nTraining SARIMA model...")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        model = SARIMAX(
            np.log1p(train),
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 12),
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        fitted = model.fit(disp=False, maxiter=200)

    # Generate test predictions.
    predictions = np.expm1(
        fitted.get_forecast(steps=24).predicted_mean
    )

    predictions = np.asarray(predictions)

    # Seasonal naive baseline.
    baseline = np.tile(train.iloc[-12:].values, 2)

    # Evaluate both approaches.
    sarima_scores = evaluate(test.values, predictions)
    baseline_scores = evaluate(test.values, baseline)

    comparison = pd.DataFrame([
        {"Model": "Seasonal Naive", **baseline_scores},
        {"Model": "SARIMA", **sarima_scores}
    ])

    print("\nMODEL PERFORMANCE")
    print(comparison.to_string(index=False))

    comparison.to_csv(
        REPORTS / "rice_model_metrics.csv",
        index=False
    )

    # Save backtest predictions.
    backtest = pd.DataFrame({
        "date": test.index,
        "actual_price": test.values,
        "sarima_prediction": predictions,
        "seasonal_naive": baseline
    })

    backtest.to_csv(
        REPORTS / "rice_24_month_backtest.csv",
        index=False
    )

    # Train again using all historical data.
    print("\nTraining final model on all available history...")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        final_model = SARIMAX(
            np.log1p(monthly),
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 12),
            enforce_stationarity=False,
            enforce_invertibility=False
        ).fit(disp=False, maxiter=200)

    # Forecast the next 24 months.
    future = final_model.get_forecast(steps=24)

    forecast_values = np.expm1(
        future.predicted_mean
    )

    intervals = future.conf_int(alpha=0.05)

    dates = pd.date_range(
        monthly.index[-1] + pd.offsets.MonthBegin(1),
        periods=24,
        freq="MS"
    )

    forecast = pd.DataFrame({
        "date": dates,
        "predicted_price": np.asarray(forecast_values),
        "lower_95": np.maximum(
            0, np.expm1(intervals.iloc[:, 0].values)
        ),
        "upper_95": np.expm1(intervals.iloc[:, 1].values)
    })

    forecast.to_csv(
        REPORTS / "rice_24_month_forecast.csv",
        index=False
    )

    # Plot backtest.
    plt.figure(figsize=(12, 6))
    plt.plot(train.index[-36:], train.iloc[-36:], label="Historical")
    plt.plot(test.index, test.values, label="Actual")
    plt.plot(test.index, predictions, label="SARIMA")
    plt.plot(test.index, baseline, label="Seasonal Naive")

    plt.title("Rice Price Forecast - Model Evaluation")
    plt.xlabel("Date")
    plt.ylabel("Price (NGN per 2.8 KG dataset unit)")
    plt.legend()
    plt.tight_layout()

    plt.savefig(REPORTS / "rice_backtest.png")
    plt.close()

    # Plot future predictions.
    plt.figure(figsize=(12, 6))
    plt.plot(monthly.index[-36:], monthly.iloc[-36:],
             label="Historical price")
    plt.plot(dates, forecast_values,
             label="24-month prediction")

    plt.fill_between(
        dates,
        forecast["lower_95"],
        forecast["upper_95"],
        alpha=0.2,
        label="95% model interval"
    )

    plt.title("Rice Price Prediction - Next 24 Months")
    plt.xlabel("Date")
    plt.ylabel("Price (NGN per 2.8 KG dataset unit)")
    plt.legend()
    plt.tight_layout()

    plt.savefig(REPORTS / "rice_24_month_forecast.png")
    plt.close()

    print("\nNEXT 24 MONTHS PREDICTION")
    print(forecast.to_string(index=False))

    print("\nAll results saved successfully!")


if __name__ == "__main__":
    main()
