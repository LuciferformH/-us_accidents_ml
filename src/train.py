"""
US Accidents - Severity Classification
F1 Score Evaluation Pipeline
Dataset: https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    f1_score, classification_report, confusion_matrix,
    precision_score, recall_score, accuracy_score
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
import joblib
import json
import time

# ─── CONFIG ─────────────────────────────────────────────────────────────────
DATA_PATH = "data/US_Accidents_March23.csv"   # update if filename differs
SAMPLE_SIZE = 100_000   # use None for full dataset (7M+ rows = slow)
TARGET = "Severity"     # 1-4 (low→high)
RANDOM_STATE = 42
OUTPUT_DIR = "outputs"
MODEL_DIR = "models"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ─── FEATURE ENGINEERING ─────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    "Distance(mi)", "Temperature(F)", "Wind_Chill(F)", "Humidity(%)",
    "Pressure(in)", "Visibility(mi)", "Wind_Speed(mph)", "Precipitation(in)",
    "Start_Lat", "Start_Lng"
]

BOOL_FEATURES = [
    "Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit",
    "Railway", "Roundabout", "Station", "Stop", "Traffic_Calming",
    "Traffic_Signal", "Turning_Loop"
]

WEATHER_COL = "Weather_Condition"
WIND_DIR_COL = "Wind_Direction"
SUNRISE_COL = "Sunrise_Sunset"
SIDE_COL = "Side"


def load_data(path: str, sample: int | None = SAMPLE_SIZE) -> pd.DataFrame:
    print(f"\n{'='*60}")
    print("  US Accidents - Severity Classification ML Pipeline")
    print(f"{'='*60}\n")
    print(f"[1/6] Loading data from: {path}")
    df = pd.read_csv(path, low_memory=False, nrows=sample)
    print(f"      Loaded {len(df):,} rows × {df.shape[1]} columns")
    return df


def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    print("\n[2/6] Preprocessing & Feature Engineering")

    # Drop duplicates & irrelevant cols
    df = df.drop_duplicates()
    drop_cols = ["ID", "Description", "Street", "City", "County", "State",
                 "Zipcode", "Country", "Airport_Code", "Weather_Timestamp",
                 "Civil_Twilight", "Nautical_Twilight", "Astronomical_Twilight",
                 "End_Lat", "End_Lng", "End_Time", "Timezone",
                 "Number", "Wind_Chill(F)"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    # Target
    y = df[TARGET].copy()
    df = df.drop(columns=[TARGET])

    # Time features from Start_Time
    if "Start_Time" in df.columns:
        dt = pd.to_datetime(df["Start_Time"], errors="coerce")
        df["hour"] = dt.dt.hour
        df["month"] = dt.dt.month
        df["weekday"] = dt.dt.weekday
        df["is_weekend"] = (df["weekday"] >= 5).astype(int)
        df["is_rush_hour"] = dt.dt.hour.isin([7,8,9,16,17,18]).astype(int)
        df = df.drop(columns=["Start_Time"])

    # Encode categoricals
    le = LabelEncoder()
    for col in [WEATHER_COL, WIND_DIR_COL, SUNRISE_COL, SIDE_COL]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")
            df[col] = le.fit_transform(df[col].astype(str))

    # Bool → int
    for col in BOOL_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype(int)

    # Keep only numeric columns
    df = df.select_dtypes(include=[np.number])

    print(f"      Features after preprocessing: {df.shape[1]}")
    print(f"      Target distribution:\n{y.value_counts().sort_index()}")
    return df, y


def build_features(X_df: pd.DataFrame) -> np.ndarray:
    """Impute missing values and scale."""
    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(X_df)
    return X, imputer, X_df.columns.tolist()


def train_and_evaluate(X_train, X_test, y_train, y_test,
                       feature_names) -> dict:
    print("\n[4/6] Training Models & Computing F1 Scores")
    print(f"      Train: {len(X_train):,}  |  Test: {len(X_test):,}\n")

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=500, solver="lbfgs", C=1.0,
            random_state=RANDOM_STATE, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_split=50, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=12, min_samples_split=30,
            random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100, max_depth=5, learning_rate=0.1,
            random_state=RANDOM_STATE),
    }

    results = {}
    best_f1 = -1
    best_name = ""
    best_model = None

    for name, model in models.items():
        print(f"  ▸ {name}")
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        y_pred = model.predict(X_test)

        f1_macro  = f1_score(y_test, y_pred, average="macro",   zero_division=0)
        f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        f1_per_class = f1_score(y_test, y_pred, average=None,   zero_division=0)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_test, y_pred,    average="weighted", zero_division=0)

        results[name] = {
            "F1 Macro":     round(f1_macro, 4),
            "F1 Weighted":  round(f1_weighted, 4),
            "F1 Per Class": {f"Severity {i+1}": round(v, 4)
                             for i, v in enumerate(f1_per_class)},
            "Accuracy":     round(acc, 4),
            "Precision":    round(prec, 4),
            "Recall":       round(rec, 4),
            "Train Time(s)": round(train_time, 2),
        }

        print(f"      F1 Macro={f1_macro:.4f}  F1 Weighted={f1_weighted:.4f}"
              f"  Acc={acc:.4f}  [{train_time:.1f}s]")

        if f1_weighted > best_f1:
            best_f1 = f1_weighted
            best_name = name
            best_model = model

        # Save model
        joblib.dump(model, f"{MODEL_DIR}/{name.replace(' ','_')}.pkl")

    print(f"\n  ★  Best Model: {best_name}  (F1 Weighted={best_f1:.4f})")

    # Detailed report for best model
    y_pred_best = best_model.predict(X_test)
    report = classification_report(
        y_test, y_pred_best,
        target_names=[f"Severity {i}" for i in sorted(y_test.unique())],
        zero_division=0
    )
    results["_best_model"] = best_name
    results["_classification_report"] = report
    results["_confusion_matrix"] = confusion_matrix(y_test, y_pred_best).tolist()

    # Feature importance (best model if RF or GB)
    if hasattr(best_model, "feature_importances_"):
        fi = pd.Series(best_model.feature_importances_, index=feature_names)
        top10 = fi.nlargest(10).to_dict()
        results["_top10_features"] = {k: round(v, 4) for k, v in top10.items()}

    return results


def save_results(results: dict):
    print("\n[5/6] Saving Results")
    path = f"{OUTPUT_DIR}/results.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"      Saved → {path}")

    # Pretty text report
    rpt_path = f"{OUTPUT_DIR}/f1_report.txt"
    with open(rpt_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("  US Accidents — F1 Score Report\n")
        f.write("=" * 60 + "\n\n")
        for model_name, metrics in results.items():
            if model_name.startswith("_"):
                continue
            f.write(f"Model: {model_name}\n")
            f.write("-" * 40 + "\n")
            for k, v in metrics.items():
                if isinstance(v, dict):
                    f.write(f"  {k}:\n")
                    for ck, cv in v.items():
                        f.write(f"    {ck}: {cv}\n")
                else:
                    f.write(f"  {k}: {v}\n")
            f.write("\n")

        f.write("\n" + "=" * 60 + "\n")
        f.write(f"Best Model: {results.get('_best_model','N/A')}\n\n")
        f.write("Detailed Classification Report (Best Model):\n")
        f.write(results.get("_classification_report", "") + "\n")

        if "_top10_features" in results:
            f.write("\nTop 10 Feature Importances:\n")
            for feat, imp in results["_top10_features"].items():
                f.write(f"  {feat}: {imp}\n")

    print(f"      Saved → {rpt_path}")


def main():
    if not os.path.exists(DATA_PATH):
        # Generate synthetic demo data if real CSV not present
        print(f"\n⚠  Dataset not found at '{DATA_PATH}'.")
        print("   Running with SYNTHETIC demo data (1,000 rows).")
        print("   Place your Kaggle CSV at data/US_Accidents_March23.csv\n")
        from generate_demo_data import generate_demo
        df = generate_demo()
    else:
        df = load_data(DATA_PATH, SAMPLE_SIZE)

    X_df, y = preprocess(df)

    print("\n[3/6] Splitting Data (80/20 stratified)")
    X_arr, imputer, feat_names = build_features(X_df)
    X_train, X_test, y_train, y_test = train_test_split(
        X_arr, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)

    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
    joblib.dump(imputer, f"{MODEL_DIR}/imputer.pkl")

    results = train_and_evaluate(X_train, X_test, y_train, y_test, feat_names)

    save_results(results)

    print("\n[6/6] Done! ✓")
    print(f"      Results  → {OUTPUT_DIR}/results.json")
    print(f"      Report   → {OUTPUT_DIR}/f1_report.txt")
    print(f"      Models   → {MODEL_DIR}/")
    print()


if __name__ == "__main__":
    main()
