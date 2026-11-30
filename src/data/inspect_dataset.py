from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    files = sorted(RAW_DIR.glob("*.csv"))
    if not files:
        print(f"No CSV found. Download the dataset and put it here:\n{RAW_DIR}")
        sys.exit(1)

    path = files[0]
    print(f"Reading: {path.name}")
    # Read a sample first so malformed/very large files are easier to diagnose.
    df = pd.read_csv(path, low_memory=False)

    lines = []
    lines.append(f"File: {path.name}")
    lines.append(f"Rows: {len(df):,}")
    lines.append(f"Columns: {len(df.columns):,}")
    lines.append("\nCOLUMN NAMES:")
    lines.extend(map(str, df.columns.tolist()))

    date_candidates = [
        c for c in df.columns
        if str(c).lower() in {"date", "price_date", "month_date", "timestamp"}
    ]
    lines.append("\nDATE CANDIDATES:")
    lines.append(str(date_candidates))

    for col in date_candidates:
        parsed = pd.to_datetime(df[col], errors="coerce")
        lines.append(
            f"{col}: valid={parsed.notna().sum():,}; "
            f"min={parsed.min()}; max={parsed.max()}"
        )

    lines.append("\nMISSING VALUES (top 30):")
    lines.append(df.isna().sum().sort_values(ascending=False).head(30).to_string())

    numeric = df.select_dtypes(include="number")
    lines.append("\nNUMERIC COLUMNS (possible price fields; inspect units/metadata before modelling):")
    lines.append(", ".join(map(str, numeric.columns.tolist())))

    lines.append("\nSAMPLE ROWS:")
    lines.append(df.head(5).to_string(index=False))

    report = "\n".join(lines)
    out = REPORT_DIR / "dataset_audit.txt"
    out.write_text(report, encoding="utf-8")

    print(report[:12000])
    print(f"\nFull audit saved to: {out}")

if __name__ == "__main__":
    main()
