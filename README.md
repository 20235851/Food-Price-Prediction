# AI-Based Food Price Prediction System

A Python project for analysing Nigerian food-price time series and forecasting selected commodities up to 24 months ahead.

## 1. Dataset

Primary candidate: World Bank, *Nigeria - Monthly Food Price Estimates by Product and Market*.
- Coverage listed by the catalog: 73 markets, January 2007–November 2026.
- The data are modelled monthly price estimates; do not describe every value as a directly observed market quote.
- Catalog: https://microdata.worldbank.org/catalog/4503
- Data dictionary: https://microdata.worldbank.org/catalog/4503/data-dictionary

Alternative / validation source: WFP Nigeria food prices via HDX:
https://data.humdata.org/dataset/wfp-food-prices-for-nigeria

Download the CSV from the source and save it in `data/raw/`. Do not rename the original columns before running the audit.

## 2. Setup

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## 3. Inspect the downloaded data

Place the downloaded CSV in `data/raw/`, then run:

```bash
python src/data/inspect_dataset.py
```

The script reports the file, shape, columns, date range, missingness and candidate numeric price columns. It also saves a compact report to `reports/dataset_audit.txt`.

## 4. Important modelling rules

- Keep dates in chronological order.
- Forecast one commodity-market series at a time initially.
- Do not randomly shuffle time-series rows.
- Hold out the latest 24 months for a genuine 24-month backtest when enough history is available.
- Compare models against a simple seasonal-naive baseline.
- Report MAE and RMSE; report MAPE only when actual prices are non-zero.
- Clearly label forecasts as estimates, not guaranteed future prices.

## Project status

Starter scaffold created. Dataset inspection is the first milestone. Model development begins after the actual file structure and price units have been verified.
