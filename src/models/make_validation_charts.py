
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"

summary = pd.read_csv(
    REPORTS / "rice_rolling_model_summary.csv"
)

folds = pd.read_csv(
    REPORTS / "rice_rolling_fold_results.csv"
)

# Chart 1: Average MAE
chart = summary.sort_values("average_MAE")

plt.figure(figsize=(11, 6))
plt.bar(chart["model"], chart["average_MAE"])
plt.title("Rice Forecasting Models - Rolling Validation")
plt.xlabel("Forecasting Model")
plt.ylabel("Average MAE (NGN)")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(
    REPORTS / "rice_rolling_validation_comparison.png",
    dpi=160
)
plt.close()

# Chart 2: Performance across validation folds
plt.figure(figsize=(12, 6))

for model, group in folds.groupby("model"):
    plt.plot(
        group["fold"],
        group["MAE"],
        marker="o",
        label=model
    )

plt.title("Model MAE Across Rolling Validation Windows")
plt.xlabel("Validation Fold")
plt.ylabel("MAE (NGN)")
plt.xticks(sorted(folds["fold"].unique()))
plt.legend()
plt.tight_layout()

plt.savefig(
    REPORTS / "rice_rolling_fold_errors.png",
    dpi=160
)
plt.close()

print("CHARTS GENERATED SUCCESSFULLY")
print("rice_rolling_validation_comparison.png")
print("rice_rolling_fold_errors.png")
