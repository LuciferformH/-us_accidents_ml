"""
predict.py — Load trained model and predict on new data
Usage:  python src/predict.py --input data/new_accidents.csv
"""

import argparse
import pandas as pd
import numpy as np
import joblib
import json
import os, warnings
warnings.filterwarnings("ignore")

MODEL_DIR = "models"

def load_artifacts(model_name: str = "Random_Forest"):
    model   = joblib.load(f"{MODEL_DIR}/{model_name}.pkl")
    scaler  = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    imputer = joblib.load(f"{MODEL_DIR}/imputer.pkl")
    return model, scaler, imputer


def predict(input_csv: str, model_name: str = "Random_Forest"):
    print(f"Loading model: {model_name}")
    model, scaler, imputer = load_artifacts(model_name)

    df = pd.read_csv(input_csv, low_memory=False)
    print(f"Loaded {len(df):,} rows for prediction")

    # Same preprocessing as train.py
    from train import preprocess
    if "Severity" in df.columns:
        y_true = df["Severity"].copy()
    else:
        y_true = None

    X_df, _ = preprocess(df)

    X = imputer.transform(X_df.select_dtypes(include=[np.number]))
    X = scaler.transform(X)

    y_pred = model.predict(X)
    df["Predicted_Severity"] = y_pred

    out_path = "outputs/predictions.csv"
    df[["Predicted_Severity"]].to_csv(out_path, index=False)
    print(f"Predictions saved → {out_path}")

    if y_true is not None:
        from sklearn.metrics import f1_score, classification_report
        f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        print(f"\nF1 Weighted (on provided labels): {f1:.4f}")
        print(classification_report(y_true, y_pred, zero_division=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default="data/US_Accidents_March23.csv")
    parser.add_argument("--model",  default="Random_Forest")
    args = parser.parse_args()
    predict(args.input, args.model)
