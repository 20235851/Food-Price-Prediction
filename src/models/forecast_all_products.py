
"""
Forecast all 16 Nigerian food products using the existing five models.

Validation:
- Expanding-window chronological validation
- 24-month test horizon
- 12-month step between folds
- Initial training period: 119 months
- Model selection: lowest average MAE

Outputs:
- reports/all_products_rolling_validation.csv
- reports/all_products_model_ranking.csv
- reports/all_products_24_month_forecasts.csv
- reports/all_products_monthly_history.csv
- reports/all_products_run_status.csv
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

# Reuse the models and feature engineering already implemented.
from compare_models import (
    DATA_FILE,
    REPORTS,
    XGBOOST_AVAILABLE,
    fit_predict_sarima,
    fit_predict_holt_winters,
    fit_predict_random_forest,
    fit_predict_xgboost,
    seasonal_naive,
)

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

FORECAST_HORIZON = 24
INITIAL_TRAIN_MONTHS = 119
STEP_MONTHS = 12
MIN_HISTORY = 119

PRODUCTS = {
    "beans": "Beans",
    "meat_beef": "Beef",
    "eggs": "Eggs",
    "fish": "Fish",
    "gari_fao": "Gari",
    "meat_goat": "Goat Meat",
    "groundnuts": "Groundnuts",
    "maize_fao": "Maize",
    "maize_flour": "Maize Flour",
    "milk": "Milk",
    "millet": "Millet",
    "onions": "Onions",
    "rice": "Rice",
    "rice_fao": "Rice (FAO)",
    "sorghum_fao": "Sorghum",
    "yam": "Yam",
}

REPORTS.mkdir(parents=True, exist_ok=True)

MODEL_FUNCTIONS = {
    "SARIMA": fit_predict_sarima,
    "Holt-Winters": fit_predict_holt_winters,
    "Random Forest": fit_predict_random_forest,
}

if XGBOOST_AVAILABLE:
    MODEL_FUNCTIONS["XGBoost"] = fit_predict_xgboost


# ---------------------------------------------------------
# DATA LOADING
# ---------------------------------------------------------

def load_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}\n"
            "Run python src/data/prepare_dataset.py first."
        )

    df = pd.read_csv(DATA_FILE, parse_dates=["price_date"])

    required = {"price_date", "product_code", "price"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing)}"
        )

    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["price_date", "product_code", "price"])
    df = df[df["price"] > 0].copy()

    return df


def load_product_series(df, product_code):
    part = df[df["product_code"] == product_code].copy()

    if part.empty:
        raise ValueError(f"No observations found for {product_code}")

    # Same aggregation used by the existing rice forecasting model:
    # unweighted median of available market-level prices per month.
    monthly = (
        part.groupby(
            pd.Grouper(key="price_date", freq="MS")
        )["price"]
        .median()
        .sort_index()
        .asfreq("MS")
    )

    missing = int(monthly.isna().sum())

    if missing:
        monthly = monthly.interpolate(
            method="time",
            limit_direction="both"
        )

    monthly = monthly.astype(float)

    if len(monthly) < MIN_HISTORY:
        raise ValueError(
            f"Insufficient monthly history: {len(monthly)} "
            f"observations; minimum is {MIN_HISTORY}."
        )

    if not np.isfinite(monthly.to_numpy()).all():
        raise ValueError("Series contains invalid values.")

    if (monthly <= 0).any():
        raise ValueError("Series contains non-positive prices.")

    return monthly, missing


# ---------------------------------------------------------
# EVALUATION METRICS
# ---------------------------------------------------------

def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = float(np.mean(np.abs(actual - predicted)))
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))

    valid = np.abs(actual) > 1e-12

    if valid.any():
        mape = float(
            np.mean(
                np.abs(
                    (actual[valid] - predicted[valid])
                    / actual[valid]
                )
            ) * 100
        )
    else:
        mape = np.nan

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_percent": mape,
    }


# ---------------------------------------------------------
# ROLLING VALIDATION
# ---------------------------------------------------------

def validate_product(series, product_code, product_name):
    fold_results = []
    successful_models = set()

    fold_number = 0
    train_end = INITIAL_TRAIN_MONTHS

    print(f"\nRolling validation: {product_name}")

    while train_end + FORECAST_HORIZON <= len(series):
        fold_number += 1

        train = series.iloc[:train_end]
        test = series.iloc[
            train_end:train_end + FORECAST_HORIZON
        ]

        print(
            f"  Fold {fold_number}: "
            f"training {train.index[0]:%Y-%m} to "
            f"{train.index[-1]:%Y-%m}; "
            f"testing {test.index[0]:%Y-%m} to "
            f"{test.index[-1]:%Y-%m}"
        )

        predictions = {
            "Seasonal Naive": seasonal_naive(
                train, FORECAST_HORIZON
            )
        }

        for model_name, model_function in MODEL_FUNCTIONS.items():
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    prediction = model_function(
                        train, FORECAST_HORIZON
                    )

                prediction = np.asarray(
                    prediction, dtype=float
                )

                if len(prediction) != FORECAST_HORIZON:
                    raise ValueError("Incorrect forecast length.")

                if not np.isfinite(prediction).all():
                    raise ValueError("Invalid prediction values.")

                predictions[model_name] = prediction

            except Exception as exc:
                print(
                    f"    {model_name} failed: "
                    f"{type(exc).__name__}: {exc}"
                )

        for model_name, prediction in predictions.items():
            metrics = calculate_metrics(
                test.to_numpy(), prediction
            )

            fold_results.append({
                "product_code": product_code,
                "product_name": product_name,
                "fold": fold_number,
                "train_start": train.index[0],
                "train_end": train.index[-1],
                "test_start": test.index[0],
                "test_end": test.index[-1],
                "model": model_name,
                **metrics,
            })

            successful_models.add(model_name)

        train_end += STEP_MONTHS

    if not fold_results:
        raise ValueError(
            "No validation folds could be completed."
        )

    return pd.DataFrame(fold_results), successful_models


# ---------------------------------------------------------
# MODEL RANKING
# ---------------------------------------------------------

def rank_product_models(fold_results):
    ranking = (
        fold_results.groupby("model")
        .agg(
            folds_completed=("fold", "nunique"),
            average_MAE=("MAE", "mean"),
            std_MAE=("MAE", "std"),
            average_RMSE=("RMSE", "mean"),
            average_MAPE=("MAPE_percent", "mean"),
        )
        .reset_index()
        .sort_values(
            ["average_MAE", "average_RMSE"],
            ascending=True
        )
        .reset_index(drop=True)
    )

    ranking.insert(
        0, "rank", np.arange(1, len(ranking) + 1)
    )

    return ranking


# ---------------------------------------------------------
# FINAL 24-MONTH FORECAST
# ---------------------------------------------------------

def generate_forecast(series, product_code, product_name, winner):
    future_dates = pd.date_range(
        start=series.index[-1] + pd.offsets.MonthBegin(1),
        periods=FORECAST_HORIZON,
        freq="MS",
    )

    if winner == "Seasonal Naive":
        predictions = seasonal_naive(
            series, FORECAST_HORIZON
        )
    else:
        predictions = MODEL_FUNCTIONS[winner](
            series, FORECAST_HORIZON
        )

    return pd.DataFrame({
        "date": future_dates,
        "product_code": product_code,
        "product_name": product_name,
        "predicted_price_ngn": np.maximum(
            0, np.asarray(predictions, dtype=float)
        ),
        "selected_model": winner,
        "forecast_month": np.arange(
            1, FORECAST_HORIZON + 1
        ),
    })


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    print("=" * 65)
    print("NIGERIA FOOD PRICE FORECASTING - ALL 16 PRODUCTS")
    print("=" * 65)

    df = load_dataset()

    print(f"Dataset rows: {len(df):,}")
    print(
        f"Dataset period: {df['price_date'].min():%Y-%m} "
        f"to {df['price_date'].max():%Y-%m}"
    )

    all_validation = []
    all_rankings = []
    all_forecasts = []
    all_history = []
    run_status = []

    for product_code, product_name in PRODUCTS.items():
        print("\n" + "=" * 65)
        print(f"PRODUCT: {product_name}")
        print("=" * 65)

        try:
            series, missing_months = load_product_series(
                df, product_code
            )

            print(f"Monthly observations: {len(series)}")
            print(
                f"Period: {series.index[0]:%Y-%m} "
                f"to {series.index[-1]:%Y-%m}"
            )
            print(f"Interpolated months: {missing_months}")

            validation, _ = validate_product(
                series, product_code, product_name
            )

            ranking = rank_product_models(validation)

            winner = str(ranking.iloc[0]["model"])

            forecast = generate_forecast(
                series,
                product_code,
                product_name,
                winner,
            )

            validation["interpolated_months"] = missing_months
            ranking.insert(0, "product_name", product_name)
            ranking.insert(0, "product_code", product_code)

            all_validation.append(validation)
            all_rankings.append(ranking)
            all_forecasts.append(forecast)

            history = pd.DataFrame({
                "date": series.index,
                "product_code": product_code,
                "product_name": product_name,
                "historical_price_ngn": series.to_numpy(),
            })
            all_history.append(history)

            run_status.append({
                "product_code": product_code,
                "product_name": product_name,
                "status": "SUCCESS",
                "observations": len(series),
                "interpolated_months": missing_months,
                "folds_completed": validation["fold"].nunique(),
                "selected_model": winner,
                "error": "",
            })

            print("\nMODEL RANKING")
            print(
                ranking[
                    [
                        "rank",
                        "model",
                        "folds_completed",
                        "average_MAE",
                        "average_RMSE",
                        "average_MAPE",
                    ]
                ].to_string(index=False)
            )

            print(f"\nSelected model: {winner}")
            print("24-month forecast generated successfully.")

        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"

            print(f"\nPRODUCT SKIPPED: {message}")

            run_status.append({
                "product_code": product_code,
                "product_name": product_name,
                "status": "FAILED",
                "observations": 0,
                "interpolated_months": 0,
                "folds_completed": 0,
                "selected_model": "",
                "error": message,
            })

    # -----------------------------------------------------
    # SAVE ALL REPORTS
    # -----------------------------------------------------

    def save_combined(items, filename):
        if items:
            pd.concat(items, ignore_index=True).to_csv(
                REPORTS / filename,
                index=False
            )

    save_combined(
        all_validation,
        "all_products_rolling_validation.csv"
    )

    save_combined(
        all_rankings,
        "all_products_model_ranking.csv"
    )

    save_combined(
        all_forecasts,
        "all_products_24_month_forecasts.csv"
    )

    save_combined(
        all_history,
        "all_products_monthly_history.csv"
    )

    pd.DataFrame(run_status).to_csv(
        REPORTS / "all_products_run_status.csv",
        index=False
    )

    # -----------------------------------------------------
    # FINAL SUMMARY
    # -----------------------------------------------------

    status_df = pd.DataFrame(run_status)

    successful = int(
        (status_df["status"] == "SUCCESS").sum()
    )

    failed = len(status_df) - successful

    print("\n" + "=" * 65)
    print("MULTI-PRODUCT FORECASTING COMPLETED")
    print("=" * 65)

    print(f"Products processed successfully: {successful}/16")
    print(f"Products requiring attention: {failed}")

    if all_rankings:
        print("\nSELECTED MODELS")
        print(
            pd.concat(all_rankings, ignore_index=True)
            .query("rank == 1")[
                ["product_name", "model", "average_MAE"]
            ]
            .to_string(index=False)
        )

    print("\nREPORTS SAVED:")

    for filename in [
        "all_products_rolling_validation.csv",
        "all_products_model_ranking.csv",
        "all_products_24_month_forecasts.csv",
        "all_products_monthly_history.csv",
        "all_products_run_status.csv",
    ]:
        print(f"reports/{filename}")

    if failed:
        print(
            "\nCheck all_products_run_status.csv "
            "for products that need attention."
        )


if __name__ == "__main__":
    main()
