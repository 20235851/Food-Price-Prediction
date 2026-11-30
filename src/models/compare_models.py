
"""
Advanced Food Price Model Comparison Engine

Models:
1. SARIMA
2. Holt-Winters
3. Random Forest
4. XGBoost
5. Seasonal Naive (baseline)

Forecast horizon: 24 months
Product: Rice
Currency: NGN
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
PRODUCT_NAME = "Rice"

FORECAST_HORIZON = 24
MIN_HISTORY = 72

RANDOM_STATE = 42

LAGS = (1, 2, 3, 6, 12, 18, 24)
ROLLING_WINDOWS = (3, 6, 12)


# =====================================================
# LOAD HISTORICAL DATA
# =====================================================

def load_monthly_series():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Missing dataset: {DATA_FILE}\n"
            "Run prepare_dataset.py first."
        )

    df = pd.read_csv(
        DATA_FILE,
        parse_dates=["price_date"]
    )

    part = df[
        df["product_code"] == PRODUCT_CODE
    ].copy()

    if part.empty:
        raise ValueError("Rice records not found.")

    # Monthly median across available markets.
    monthly = (
        part.groupby(
            pd.Grouper(
                key="price_date",
                freq="MS"
            )
        )["price"]
        .median()
        .sort_index()
        .asfreq("MS")
    )

    missing = monthly.isna().sum()

    if missing:
        print(
            f"Interpolating {missing} missing monthly observations."
        )

        monthly = monthly.interpolate(
            method="time",
            limit_direction="both"
        )

    monthly = monthly.astype(float)

    if len(monthly) < MIN_HISTORY:
        raise ValueError("Insufficient historical observations.")

    if not np.isfinite(monthly.to_numpy()).all():
        raise ValueError("Invalid values detected.")

    if (monthly <= 0).any():
        raise ValueError("Non-positive prices detected.")

    return monthly


# =====================================================
# MODEL EVALUATION
# =====================================================

def evaluate_model(actual, predicted):

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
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
        "MAPE_percent": mape
    }


# =====================================================
# MACHINE LEARNING FEATURES
# =====================================================

def make_feature_row(history, date):

    values = list(
        np.asarray(history, dtype=float)
    )

    if len(values) < max(LAGS):
        raise ValueError("Insufficient lag history.")

    row = {}

    # Historical prices.
    for lag in LAGS:
        row[f"lag_{lag}"] = values[-lag]

    # Rolling statistics.
    for window in ROLLING_WINDOWS:

        recent = np.asarray(
            values[-window:],
            dtype=float
        )

        row[f"rolling_mean_{window}"] = np.mean(recent)

        row[f"rolling_std_{window}"] = np.std(
            recent,
            ddof=0
        )

    # Seasonal features.
    month = date.month

    row["month_sin"] = np.sin(
        2 * np.pi * month / 12
    )

    row["month_cos"] = np.cos(
        2 * np.pi * month / 12
    )

    row["year_index"] = date.year * 12 + month

    return row


def make_supervised(series):

    rows = []
    targets = []
    dates = []

    values = series.to_numpy(dtype=float)

    for i in range(max(LAGS), len(series)):

        features = make_feature_row(
            values[:i],
            series.index[i]
        )

        rows.append(features)

        targets.append(
            np.log1p(values[i])
        )

        dates.append(series.index[i])

    X = pd.DataFrame(
        rows,
        index=dates
    )

    y = pd.Series(
        targets,
        index=dates
    )

    return X, y


def recursive_ml_forecast(model, history, future_dates):

    values = list(
        np.asarray(history, dtype=float)
    )

    predictions = []

    for date in future_dates:

        X_next = pd.DataFrame([
            make_feature_row(values, date)
        ])

        pred_log = float(
            model.predict(X_next)[0]
        )

        prediction = max(
            0.0,
            float(np.expm1(pred_log))
        )

        predictions.append(prediction)

        # Use the predicted value for the next forecast.
        values.append(prediction)

    return np.asarray(predictions)


# =====================================================
# MODEL 1: SARIMA
# =====================================================

def fit_predict_sarima(train, horizon):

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

    predictions = np.expm1(
        fitted.get_forecast(
            steps=horizon
        ).predicted_mean
    )

    return np.maximum(
        0,
        np.asarray(predictions, dtype=float)
    )


# =====================================================
# MODEL 2: HOLT-WINTERS
# =====================================================

def fit_predict_holt_winters(train, horizon):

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

    predictions = np.expm1(
        fitted.forecast(horizon)
    )

    return np.maximum(
        0,
        np.asarray(predictions, dtype=float)
    )


# =====================================================
# MODEL 3: RANDOM FOREST
# =====================================================

def fit_predict_random_forest(train, horizon):

    X, y = make_supervised(train)

    model = RandomForestRegressor(
        n_estimators=500,

        max_features=0.8,

        min_samples_leaf=2,

        random_state=RANDOM_STATE,

        n_jobs=-1
    )

    model.fit(X, y)

    future_dates = pd.date_range(
        train.index[-1] + pd.offsets.MonthBegin(1),

        periods=horizon,

        freq="MS"
    )

    return recursive_ml_forecast(
        model,
        train.to_numpy(),
        future_dates
    )


# =====================================================
# MODEL 4: XGBOOST
# =====================================================

def fit_predict_xgboost(train, horizon):

    if not XGBOOST_AVAILABLE:
        raise ImportError(
            "XGBoost is not installed. "
            "Run: python -m pip install xgboost"
        )

    X, y = make_supervised(train)

    model = XGBRegressor(
        n_estimators=500,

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

    future_dates = pd.date_range(
        train.index[-1] + pd.offsets.MonthBegin(1),

        periods=horizon,

        freq="MS"
    )

    return recursive_ml_forecast(
        model,
        train.to_numpy(),
        future_dates
    )


# =====================================================
# BASELINE MODEL
# =====================================================

def seasonal_naive(train, horizon):

    last_year = np.asarray(
        train.iloc[-12:],
        dtype=float
    )

    repeats = int(
        np.ceil(horizon / 12)
    )

    return np.tile(
        last_year,
        repeats
    )[:horizon]


# =====================================================
# COMPARE ALL MODELS
# =====================================================

def run_comparison(series):

    train = series.iloc[:-FORECAST_HORIZON]

    test = series.iloc[-FORECAST_HORIZON:]

    if len(train) < MIN_HISTORY:
        raise ValueError("Training history is too short.")

    predictions = {}
    failures = {}

    # Baseline.
    predictions["Seasonal Naive"] = seasonal_naive(
        train,
        FORECAST_HORIZON
    )

    models = {
        "SARIMA": fit_predict_sarima,

        "Holt-Winters": fit_predict_holt_winters,

        "Random Forest": fit_predict_random_forest
    }

    if XGBOOST_AVAILABLE:

        models["XGBoost"] = fit_predict_xgboost

    else:

        failures["XGBoost"] = "Not installed"

    for name, function in models.items():

        print(f"\nTraining {name}...")

        try:

            with warnings.catch_warnings():

                warnings.simplefilter("ignore")

                prediction = function(
                    train,
                    FORECAST_HORIZON
                )

            if len(prediction) != len(test):
                raise ValueError("Incorrect prediction length.")

            if not np.isfinite(prediction).all():
                raise ValueError("Invalid prediction values.")

            predictions[name] = prediction

            print(f"{name} completed.")

        except Exception as error:

            failures[name] = str(error)

            print(f"{name} failed: {error}")

    # Evaluate.
    results = []

    for name, prediction in predictions.items():

        scores = evaluate_model(
            test.to_numpy(),
            prediction
        )

        results.append({
            "Model": name,
            **scores
        })

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        ["MAE", "RMSE"]
    ).reset_index(drop=True)

    comparison.insert(
        0,
        "Rank",
        np.arange(1, len(comparison) + 1)
    )

    comparison.to_csv(
        REPORTS / "rice_model_comparison.csv",
        index=False
    )

    # Save individual predictions.
    backtest = pd.DataFrame({
        "date": test.index,
        "actual_price": test.values
    })

    for name, prediction in predictions.items():

        column = (
            name.lower()
            .replace("-", "_")
            .replace(" ", "_")
            + "_prediction"
        )

        backtest[column] = prediction

    backtest.to_csv(
        REPORTS / "rice_model_backtest_all.csv",
        index=False
    )

    return train, test, predictions, comparison, failures


# =====================================================
# TRAIN THE WINNING MODEL ON ALL HISTORY
# =====================================================

def forecast_best_model(series, winner):

    future_dates = pd.date_range(
        series.index[-1] + pd.offsets.MonthBegin(1),

        periods=FORECAST_HORIZON,

        freq="MS"
    )

    lower = np.full(
        FORECAST_HORIZON,
        np.nan
    )

    upper = np.full(
        FORECAST_HORIZON,
        np.nan
    )

    with warnings.catch_warnings():

        warnings.simplefilter("ignore")

        if winner == "SARIMA":

            model = SARIMAX(
                np.log1p(series),

                order=(1, 1, 1),

                seasonal_order=(1, 1, 1, 12),

                enforce_stationarity=False,

                enforce_invertibility=False
            ).fit(
                disp=False,
                maxiter=300
            )

            result = model.get_forecast(
                steps=FORECAST_HORIZON
            )

            point = np.maximum(
                0,
                np.expm1(
                    result.predicted_mean.to_numpy()
                )
            )

            interval = result.conf_int(
                alpha=0.05
            )

            lower = np.maximum(
                0,
                np.expm1(interval.iloc[:, 0].to_numpy())
            )

            upper = np.expm1(
                interval.iloc[:, 1].to_numpy()
            )

        elif winner == "Holt-Winters":

            model = ExponentialSmoothing(
                np.log1p(series),

                trend="add",

                damped_trend=True,

                seasonal="add",

                seasonal_periods=12,

                initialization_method="estimated"
            ).fit(
                optimized=True,
                use_brute=True
            )

            point = np.maximum(
                0,
                np.expm1(
                    model.forecast(FORECAST_HORIZON).to_numpy()
                )
            )

        elif winner == "Random Forest":

            point = fit_predict_random_forest(
                series,
                FORECAST_HORIZON
            )

        elif winner == "XGBoost":

            point = fit_predict_xgboost(
                series,
                FORECAST_HORIZON
            )

        elif winner == "Seasonal Naive":

            point = seasonal_naive(
                series,
                FORECAST_HORIZON
            )

        else:

            raise ValueError(
                f"Unknown winning model: {winner}"
            )

    forecast = pd.DataFrame({

        "date": future_dates,

        "predicted_price_ngn": point,

        "lower_95_ngn": lower,

        "upper_95_ngn": upper,

        "product": PRODUCT_NAME,

        "unit": "2.8 KG",

        "currency": "NGN",

        "selected_model": winner,

        "aggregation": "Unweighted median across available markets"
    })

    forecast.to_csv(
        REPORTS / "rice_best_model_24_month_forecast.csv",
        index=False
    )

    return forecast


# =====================================================
# VISUALIZATION
# =====================================================

def create_plots(
    series,
    train,
    test,
    predictions,
    forecast
):

    # Model comparison graph.
    plt.figure(figsize=(13, 6))

    plt.plot(
        train.index[-36:],
        train.iloc[-36:],
        label="Training history",
        linewidth=2
    )

    plt.plot(
        test.index,
        test.values,
        label="Actual prices",
        linewidth=2
    )

    for name, prediction in predictions.items():

        plt.plot(
            test.index,
            prediction,
            label=name
        )

    plt.title(
        "Rice Price Forecast - Model Comparison"
    )

    plt.xlabel("Date")

    plt.ylabel(
        "NGN per 2.8 KG dataset unit"
    )

    plt.legend(ncol=2)

    plt.tight_layout()

    plt.savefig(
        REPORTS / "rice_model_comparison.png",
        dpi=160
    )

    plt.close()

    # Best model future forecast.
    plt.figure(figsize=(13, 6))

    plt.plot(
        series.index[-48:],
        series.iloc[-48:],
        label="Historical prices"
    )

    plt.plot(
        forecast["date"],
        forecast["predicted_price_ngn"],
        label="24-month forecast"
    )

    if forecast["lower_95_ngn"].notna().all():

        plt.fill_between(
            forecast["date"],

            forecast["lower_95_ngn"],

            forecast["upper_95_ngn"],

            alpha=0.2,

            label="95% model interval"
        )

    plt.title(
        "Rice Price Forecast - Best Model"
    )

    plt.xlabel("Date")

    plt.ylabel(
        "NGN per 2.8 KG dataset unit"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        REPORTS / "rice_best_model_forecast.png",
        dpi=160
    )

    plt.close()


# =====================================================
# MAIN PROGRAM
# =====================================================

def main():

    print("=" * 60)

    print("ADVANCED FOOD PRICE FORECASTING ENGINE")

    print("=" * 60)

    print("\nLoading historical rice prices...")

    series = load_monthly_series()

    print("Observations:", len(series))

    print("Start:", series.index.min())

    print("End:", series.index.max())

    print(
        "Latest monthly median: NGN",
        round(series.iloc[-1], 2)
    )

    print("\nStarting model comparison...")

    train, test, predictions, comparison, failures = (
        run_comparison(series)
    )

    print("\nMODEL PERFORMANCE RANKING")

    print(
        comparison.to_string(index=False)
    )

    if failures:

        print("\nMODELS NOT RUN")

        for name, reason in failures.items():

            print(f"{name}: {reason}")

    winner = str(
        comparison.iloc[0]["Model"]
    )

    print("\nBEST MODEL:", winner)

    print(
        "Selection is based on the 24-month holdout MAE."
    )

    print(
        "The winner is provisional pending rolling validation."
    )

    print("\nGenerating the next 24-month forecast...")

    forecast = forecast_best_model(
        series,
        winner
    )

    create_plots(
        series,
        train,
        test,
        predictions,
        forecast
    )

    print("\nNEXT 24 MONTHS FORECAST")

    print(
        forecast.to_string(index=False)
    )

    print("\nFILES GENERATED SUCCESSFULLY")

    print("reports/rice_model_comparison.csv")

    print("reports/rice_model_backtest_all.csv")

    print("reports/rice_best_model_24_month_forecast.csv")

    print("reports/rice_model_comparison.png")

    print("reports/rice_best_model_forecast.png")


if __name__ == "__main__":

    main()
