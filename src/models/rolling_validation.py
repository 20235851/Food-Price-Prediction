
"""
ROLLING-ORIGIN FOOD PRICE VALIDATION ENGINE

Product: Rice
Forecast horizon: 24 months
Validation: Expanding-window time-series validation

Models:
1. SARIMA
2. Holt-Winters
3. Random Forest
4. XGBoost
5. Seasonal Naive baseline
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False


# =====================================================
# CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = ROOT / "data" / "processed" / "food_prices_long.csv"
REPORTS = ROOT / "reports"

REPORTS.mkdir(parents=True, exist_ok=True)

PRODUCT_CODE = "rice"
FORECAST_HORIZON = 24

INITIAL_TRAIN_MONTHS = 119
STEP_MONTHS = 12

RANDOM_STATE = 42

LAGS = (1, 2, 3, 6, 12, 18, 24)
ROLLING_WINDOWS = (3, 6, 12)


# =====================================================
# LOAD DATA
# =====================================================

def load_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["price_date"]
    )

    rice = df[
        df["product_code"] == PRODUCT_CODE
    ].copy()

    if rice.empty:
        raise ValueError("Rice data not found.")

    monthly = (
        rice.groupby(
            pd.Grouper(
                key="price_date",
                freq="MS"
            )
        )["price"]
        .median()
        .sort_index()
        .asfreq("MS")
    )

    missing = int(monthly.isna().sum())

    if missing:
        print(
            f"Interpolating {missing} missing months."
        )

        monthly = monthly.interpolate(
            method="time",
            limit_direction="both"
        )

    monthly = monthly.astype(float)

    if not np.isfinite(monthly.to_numpy()).all():
        raise ValueError("Invalid values in price series.")

    if (monthly <= 0).any():
        raise ValueError("Non-positive prices detected.")

    return monthly


# =====================================================
# METRICS
# =====================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    nonzero = np.abs(actual) > 1e-12

    mape = (
        np.mean(
            np.abs(
                (actual[nonzero] - predicted[nonzero])
                / actual[nonzero]
            )
        ) * 100
        if nonzero.any()
        else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape
    }


# =====================================================
# FEATURE ENGINEERING
# =====================================================

def make_feature_row(history, date):

    values = list(
        np.asarray(history, dtype=float)
    )

    row = {}

    for lag in LAGS:
        row[f"lag_{lag}"] = values[-lag]

    for window in ROLLING_WINDOWS:

        recent = np.asarray(
            values[-window:],
            dtype=float
        )

        row[f"rolling_mean_{window}"] = np.mean(
            recent
        )

        row[f"rolling_std_{window}"] = np.std(
            recent
        )

    month = date.month

    row["month_sin"] = np.sin(
        2 * np.pi * month / 12
    )

    row["month_cos"] = np.cos(
        2 * np.pi * month / 12
    )

    row["year_index"] = (
        date.year * 12 + month
    )

    return row


def make_supervised(series):

    X = []
    y = []
    dates = []

    values = series.to_numpy(dtype=float)

    for i in range(max(LAGS), len(series)):

        features = make_feature_row(
            values[:i],
            series.index[i]
        )

        X.append(features)

        y.append(
            np.log1p(values[i])
        )

        dates.append(
            series.index[i]
        )

    return (
        pd.DataFrame(X, index=dates),
        pd.Series(y, index=dates)
    )


def recursive_forecast(model, history, future_dates):

    values = list(
        np.asarray(history, dtype=float)
    )

    predictions = []

    for date in future_dates:

        features = pd.DataFrame([
            make_feature_row(values, date)
        ])

        prediction_log = float(
            model.predict(features)[0]
        )

        prediction = max(
            0,
            np.expm1(prediction_log)
        )

        predictions.append(prediction)

        values.append(prediction)

    return np.asarray(predictions)


# =====================================================
# MODEL 1: SARIMA
# =====================================================

def predict_sarima(train):

    model = SARIMAX(
        np.log1p(train),

        order=(1, 1, 1),

        seasonal_order=(1, 1, 1, 12),

        enforce_stationarity=False,

        enforce_invertibility=False
    )

    fitted = model.fit(
        disp=False,
        maxiter=300
    )

    result = fitted.get_forecast(
        steps=FORECAST_HORIZON
    )

    return np.maximum(
        0,
        np.expm1(
            result.predicted_mean.to_numpy()
        )
    )


# =====================================================
# MODEL 2: HOLT-WINTERS
# =====================================================

def predict_holt_winters(train):

    model = ExponentialSmoothing(
        np.log1p(train),

        trend="add",

        damped_trend=True,

        seasonal="add",

        seasonal_periods=12,

        initialization_method="estimated"
    )

    fitted = model.fit(
        optimized=True,
        use_brute=True
    )

    return np.maximum(
        0,
        np.expm1(
            fitted.forecast(
                FORECAST_HORIZON
            ).to_numpy()
        )
    )


# =====================================================
# MODEL 3: RANDOM FOREST
# =====================================================

def predict_random_forest(train):

    X, y = make_supervised(train)

    model = RandomForestRegressor(
        n_estimators=300,

        max_features=0.8,

        min_samples_leaf=2,

        random_state=RANDOM_STATE,

        n_jobs=-1
    )

    model.fit(X, y)

    dates = pd.date_range(
        train.index[-1] + pd.offsets.MonthBegin(1),

        periods=FORECAST_HORIZON,

        freq="MS"
    )

    return recursive_forecast(
        model,
        train.to_numpy(),
        dates
    )


# =====================================================
# MODEL 4: XGBOOST
# =====================================================

def predict_xgboost(train):

    if not XGBOOST_AVAILABLE:
        raise ImportError("XGBoost not installed.")

    X, y = make_supervised(train)

    model = XGBRegressor(
        n_estimators=300,

        max_depth=3,

        learning_rate=0.025,

        subsample=0.85,

        colsample_bytree=0.85,

        reg_alpha=0.05,

        reg_lambda=2.0,

        objective="reg:squarederror",

        random_state=RANDOM_STATE,

        n_jobs=-1
    )

    model.fit(
        X,
        y,
        verbose=False
    )

    dates = pd.date_range(
        train.index[-1] + pd.offsets.MonthBegin(1),

        periods=FORECAST_HORIZON,

        freq="MS"
    )

    return recursive_forecast(
        model,
        train.to_numpy(),
        dates
    )


# =====================================================
# MODEL 5: SEASONAL NAIVE
# =====================================================

def predict_seasonal_naive(train):

    previous_year = train.iloc[-12:].to_numpy()

    repeats = int(
        np.ceil(FORECAST_HORIZON / 12)
    )

    return np.tile(
        previous_year,
        repeats
    )[:FORECAST_HORIZON]


# =====================================================
# GENERATE VALIDATION WINDOWS
# =====================================================

def generate_windows(number_of_observations):

    windows = []

    origin = INITIAL_TRAIN_MONTHS

    while origin + FORECAST_HORIZON <= number_of_observations:

        windows.append(origin)

        origin += STEP_MONTHS

    if not windows:
        raise ValueError(
            "Not enough historical data for rolling validation."
        )

    return windows


# =====================================================
# ROLLING VALIDATION ENGINE
# =====================================================

def run_rolling_validation(series):

    windows = generate_windows(
        len(series)
    )

    print("\nVALIDATION CONFIGURATION")

    print("Total observations:", len(series))

    print("Initial training months:", INITIAL_TRAIN_MONTHS)

    print("Forecast horizon:", FORECAST_HORIZON)

    print("Step between windows:", STEP_MONTHS)

    print("Number of validation windows:", len(windows))

    model_functions = {
        "SARIMA": predict_sarima,

        "Holt-Winters": predict_holt_winters,

        "Random Forest": predict_random_forest
    }

    if XGBOOST_AVAILABLE:

        model_functions["XGBoost"] = predict_xgboost

    else:

        print("\nXGBoost unavailable. Skipping it.")

    model_functions["Seasonal Naive"] = predict_seasonal_naive

    fold_results = []
    prediction_records = []

    for fold_number, origin in enumerate(
        windows,
        start=1
    ):

        train = series.iloc[:origin]

        test = series.iloc[
            origin:origin + FORECAST_HORIZON
        ]

        print("\n" + "=" * 55)

        print(f"VALIDATION FOLD {fold_number}")

        print("=" * 55)

        print(
            f"Training: {train.index[0]:%Y-%m} "
            f"to {train.index[-1]:%Y-%m}"
        )

        print(
            f"Testing: {test.index[0]:%Y-%m} "
            f"to {test.index[-1]:%Y-%m}"
        )

        for name, function in model_functions.items():

            print(f"\nRunning {name}...")

            try:

                with warnings.catch_warnings():

                    warnings.simplefilter("ignore")

                    predictions = function(train)

                if len(predictions) != len(test):
                    raise ValueError(
                        "Prediction length does not match test period."
                    )

                if not np.isfinite(predictions).all():
                    raise ValueError(
                        "Model generated invalid predictions."
                    )

                scores = calculate_metrics(
                    test.to_numpy(),
                    predictions
                )

                fold_results.append({
                    "fold": fold_number,
                    "model": name,
                    "train_end": train.index[-1],
                    "test_start": test.index[0],
                    "test_end": test.index[-1],
                    **scores
                })

                for date, actual, predicted in zip(
                    test.index,
                    test.to_numpy(),
                    predictions
                ):

                    prediction_records.append({
                        "fold": fold_number,
                        "model": name,
                        "date": date,
                        "actual_price": actual,
                        "predicted_price": predicted
                    })

                print(
                    f"MAE: {scores['MAE']:.2f} | "
                    f"RMSE: {scores['RMSE']:.2f} | "
                    f"MAPE: {scores['MAPE']:.2f}%"
                )

            except Exception as error:

                print(
                    f"{name} failed in fold "
                    f"{fold_number}: {error}"
                )

    fold_df = pd.DataFrame(fold_results)

    prediction_df = pd.DataFrame(
        prediction_records
    )

    if fold_df.empty:
        raise RuntimeError(
            "No models completed validation successfully."
        )

    # Save fold-level scores.
    fold_df.to_csv(
        REPORTS / "rice_rolling_fold_results.csv",
        index=False
    )

    # Save every forecast and actual observation.
    prediction_df.to_csv(
        REPORTS / "rice_rolling_predictions.csv",
        index=False
    )

    # Calculate average and standard deviation of fold errors.
    summary = (
        fold_df.groupby("model")
        .agg(
            folds_completed=("fold", "nunique"),

            average_MAE=("MAE", "mean"),

            std_MAE=("MAE", "std"),

            average_RMSE=("RMSE", "mean"),

            std_RMSE=("RMSE", "std"),

            average_MAPE=("MAPE", "mean"),

            std_MAPE=("MAPE", "std")
        )
        .reset_index()
    )

    # Calculate pooled performance across all fold predictions.
    pooled_rows = []

    for name, group in prediction_df.groupby("model"):

        pooled_scores = calculate_metrics(
            group["actual_price"].to_numpy(),
            group["predicted_price"].to_numpy()
        )

        pooled_rows.append({
            "model": name,
            "pooled_MAE": pooled_scores["MAE"],
            "pooled_RMSE": pooled_scores["RMSE"],
            "pooled_MAPE": pooled_scores["MAPE"]
        })

    pooled_df = pd.DataFrame(pooled_rows)

    summary = summary.merge(
        pooled_df,
        on="model",
        how="left"
    )

    summary = summary.sort_values(
        ["average_MAE", "average_RMSE"]
    ).reset_index(drop=True)

    summary.insert(
        0,
        "rank",
        np.arange(1, len(summary) + 1)
    )

    summary.to_csv(
        REPORTS / "rice_rolling_model_summary.csv",
        index=False
    )

    return fold_df, prediction_df, summary


# =====================================================
# VISUALIZATION
# =====================================================

def create_validation_chart(summary):

    chart = summary.sort_values(
        "average_MAE",
        ascending=True
    )

    plt.figure(figsize=(11, 6))

    plt.bar(
        chart["model"],
        chart["average_MAE"]
    )

    plt.title(
        "Rice Forecasting Models - Rolling Validation"
    )

    plt.xlabel("Forecasting model")

    plt.ylabel("Average MAE (NGN)")

    plt.xticks(
        rotation=20,
        ha="right"
    )

    plt.tight_layout()

    plt.savefig(
        REPORTS / "rice_rolling_validation_comparison.png",
        dpi=160
    )

    plt.close()


def create_fold_chart(fold_df):

    plt.figure(figsize=(12, 6))

    for model_name, group in fold_df.groupby("model"):

        plt.plot(
            group["fold"],
            group["MAE"],
            marker="o",
            label=model_name
        )

    plt.title(
        "Model MAE Across Rolling Validation Windows"
    )

    plt.xlabel("Validation fold")

    plt.ylabel("MAE (NGN)")

    plt.xticks(sorted(fold_df["fold"].unique()))

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        REPORTS / "rice_rolling_fold_errors.png",
        dpi=160
    )

    plt.close()


# =====================================================
# MAIN
# =====================================================

def main():

    print("=" * 60)

    print("ROLLING-ORIGIN VALIDATION ENGINE")

    print("=" * 60)

    print("\nLoading historical rice prices...")

    series = load_data()

    print("Observations:", len(series))

    print("Start:", series.index.min())

    print("End:", series.index.max())

    fold_df, prediction_df, summary = (
        run_rolling_validation(series)
    )

    print("\n" + "=" * 60)

    print("ROLLING VALIDATION MODEL RANKING")

    print("=" * 60)

    print(
        summary.to_string(index=False)
    )

    winner = str(
        summary.iloc[0]["model"]
    )

    print("\nBEST MODEL:", winner)

    print(
        "Selection based on average MAE "
        "across completed validation folds."
    )

    print("\nGenerating charts...")

    create_validation_chart(summary)

    create_fold_chart(fold_df)

    print("\nVALIDATION COMPLETED")

    print("\nGenerated files:")

    print("reports/rice_rolling_fold_results.csv")

    print("reports/rice_rolling_predictions.csv")

    print("reports/rice_rolling_model_summary.csv")

    print(
        "reports/rice_rolling_validation_comparison.png"
    )

    print("reports/rice_rolling_fold_errors.png")


if __name__ == "__main__":

    main()
