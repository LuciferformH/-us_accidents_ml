"""
eda.py — Exploratory Data Analysis for US Accidents Dataset
Run: python src/eda.py
Outputs summary stats to outputs/eda_summary.txt
"""

import pandas as pd
import numpy as np
import os, warnings
warnings.filterwarnings("ignore")

DATA_PATH = "data/US_Accidents_March23.csv"
SAMPLE = 50_000
OUTPUT = "outputs/eda_summary.txt"
os.makedirs("outputs", exist_ok=True)

def eda():
    if not os.path.exists(DATA_PATH):
        print("Dataset not found. Run generate_demo_data.py first or place CSV in data/")
        return

    print("Loading data for EDA...")
    df = pd.read_csv(DATA_PATH, nrows=SAMPLE, low_memory=False)

    lines = []
    lines.append("=" * 60)
    lines.append("  US Accidents EDA Summary")
    lines.append("=" * 60)
    lines.append(f"\nShape: {df.shape}")
    lines.append(f"\nTarget (Severity) Distribution:")
    lines.append(str(df["Severity"].value_counts().sort_index()))
    lines.append(f"\nMissing Values (top 20):")
    miss = df.isnull().sum().sort_values(ascending=False).head(20)
    lines.append(str(miss))
    lines.append(f"\nNumeric Summary:")
    num_cols = ["Distance(mi)", "Temperature(F)", "Humidity(%)",
                "Visibility(mi)", "Wind_Speed(mph)", "Precipitation(in)"]
    existing = [c for c in num_cols if c in df.columns]
    lines.append(str(df[existing].describe().round(2)))
    lines.append(f"\nSeverity by Weather Condition (top 10):")
    if "Weather_Condition" in df.columns:
        grp = df.groupby("Weather_Condition")["Severity"].mean().sort_values(ascending=False).head(10)
        lines.append(str(grp))
    lines.append(f"\nSeverity by Sunrise/Sunset:")
    if "Sunrise_Sunset" in df.columns:
        lines.append(str(df.groupby("Sunrise_Sunset")["Severity"].value_counts(normalize=True).round(3)))

    report = "\n".join(lines)
    print(report)
    with open(OUTPUT, "w") as f:
        f.write(report)
    print(f"\nSaved → {OUTPUT}")

if __name__ == "__main__":
    eda()
