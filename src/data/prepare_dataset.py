
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

PROCESSED.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

PRODUCTS = {
    "beans": "Beans",
    "eggs": "Eggs",
    "fish": "Fish",
    "gari_fao": "Gari",
    "groundnuts": "Groundnuts",
    "maize_fao": "Maize",
    "maize_flour": "Maize Flour",
    "meat_beef": "Beef",
    "meat_goat": "Goat Meat",
    "milk": "Milk",
    "millet": "Millet",
    "onions": "Onions",
    "rice": "Rice",
    "rice_fao": "Rice (FAO)",
    "sorghum_fao": "Sorghum",
    "yam": "Yam"
}

UNITS = {
    "beans": "2.5 KG",
    "eggs": "30 pcs",
    "fish": "1 KG",
    "gari_fao": "1 KG",
    "groundnuts": "2.2 KG",
    "maize_fao": "1 KG",
    "maize_flour": "2.1 KG",
    "meat_beef": "1 KG",
    "meat_goat": "1 KG",
    "milk": "400 G",
    "millet": "2.6 KG",
    "onions": "0.5 KG",
    "rice": "2.8 KG",
    "rice_fao": "1 KG",
    "sorghum_fao": "1 KG",
    "yam": "2.5 KG"
}


def main():
    files = list(RAW.glob("NGA_RTFP_mkt_*.csv"))

    if not files:
        raise FileNotFoundError(
            "Detailed World Bank CSV not found in data/raw/"
        )

    source = files[0]
    print(f"Loading: {source.name}")

    df = pd.read_csv(source, low_memory=False)

    df["price_date"] = pd.to_datetime(
        df["price_date"], errors="coerce"
    )

    records = []

    for code, name in PRODUCTS.items():
        column = f"c_{code}"

        if column not in df.columns:
            print(f"Missing column: {column}")
            continue

        part = df[
            [
                "price_date",
                "adm1_name",
                "adm2_name",
                "mkt_name",
                "geo_id",
                "currency",
                column
            ]
        ].copy()

        part = part.rename(columns={
            column: "price",
            "adm1_name": "state",
            "adm2_name": "lga",
            "mkt_name": "market"
        })

        part["product_code"] = code
        part["product"] = name
        part["unit"] = UNITS[code]

        part["price"] = pd.to_numeric(
            part["price"], errors="coerce"
        )

        part = part.dropna(
            subset=["price_date", "price", "market"]
        )

        part = part[part["price"] > 0]

        records.append(part)

    if not records:
        raise ValueError("No valid closing price records found.")

    clean = pd.concat(records, ignore_index=True)

    clean = clean.sort_values(
        ["product_code", "market", "price_date"]
    )

    clean.to_csv(
        PROCESSED / "food_prices_long.csv",
        index=False
    )

    summary = clean.groupby("product").agg(
        records=("price", "count"),
        markets=("market", "nunique"),
        states=("state", "nunique"),
        first_date=("price_date", "min"),
        last_date=("price_date", "max"),
        average_price=("price", "mean"),
        minimum_price=("price", "min"),
        maximum_price=("price", "max")
    ).reset_index()

    summary.to_csv(
        REPORTS / "product_data_summary.csv",
        index=False
    )

    print("\nDATA PREPARATION COMPLETE")
    print(f"Total cleaned records: {len(clean):,}")
    print(f"Products: {clean['product'].nunique()}")
    print(f"Markets: {clean['market'].nunique()}")

    print("\nPRODUCT SUMMARY:")
    print(summary.to_string(index=False))

    print("\nSaved:")
    print(PROCESSED / "food_prices_long.csv")
    print(REPORTS / "product_data_summary.csv")


if __name__ == "__main__":
    main()
