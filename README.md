# US Accidents — Severity Classification & F1 Score Evaluation

> **Dataset**: [US Accidents (Kaggle)](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents)  
> **Task**: Multi-class classification (Severity 1–4)  
> **Primary Metric**: F1 Score (Macro & Weighted)

---

## Project Structure

```
us_accidents_ml/
├── data/                         ← Place Kaggle CSV here
│   └── US_Accidents_March23.csv  ← Download from Kaggle
├── notebooks/
│   └── US_Accidents_F1_Score.ipynb   ← Interactive walkthrough
├── src/
│   ├── train.py                  ← Main ML pipeline (4 models)
│   ├── predict.py                ← Inference on new data
│   ├── eda.py                    ← Exploratory Data Analysis
│   └── generate_demo_data.py     ← Synthetic data (no download needed)
├── outputs/                      ← Auto-generated reports & plots
├── models/                       ← Saved .pkl model files
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Get the Dataset (optional — demo mode works without it)
1. Go to https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents
2. Download **US_Accidents_March23.csv** (or latest version)
3. Place it in the `data/` folder

### 3. Run the Full Pipeline
```bash
cd us_accidents_ml
python src/train.py
```

**Without the dataset**: the pipeline auto-generates synthetic demo data and runs end-to-end.

### 4. View Results
- `outputs/f1_report.txt`  — Full F1 scores for all models
- `outputs/results.json`   — Machine-readable results
- `models/`                — Saved model `.pkl` files

### 5. Predict on New Data
```bash
python src/predict.py --input data/new_accidents.csv --model Random_Forest
```

### 6. Jupyter Notebook
```bash
jupyter notebook notebooks/US_Accidents_F1_Score.ipynb
```

---

## Models Trained

| Model | Details |
|-------|---------|
| Logistic Regression | Multinomial, L2, lbfgs solver |
| Decision Tree | max_depth=8 |
| **Random Forest** | 150 trees, max_depth=12 (usually best) |
| Gradient Boosting | 100 estimators, lr=0.1 |

---

## Features Used

| Category | Features |
|----------|---------|
| **Numeric** | Distance, Temperature, Humidity, Pressure, Visibility, Wind Speed, Precipitation, Lat/Lng |
| **Time** | Hour, Month, Weekday, Is Weekend, Is Rush Hour |
| **Categorical** | Weather Condition, Wind Direction, Sunrise/Sunset, Side |
| **Boolean** | Junction, Traffic Signal, Crossing, Stop, Railway, … (13 features) |

---

## Target Variable

**Severity** — 1 (lowest impact) to 4 (highest impact) on traffic flow.

Typical class distribution in full dataset:
```
Severity 1:  ~3%
Severity 2:  ~72%
Severity 3:  ~20%
Severity 4:  ~5%
```
→ **Imbalanced** → weighted F1 is the key metric.

---

## Outputs

After running `train.py`, the `outputs/` folder will contain:

| File | Description |
|------|-------------|
| `f1_report.txt` | F1 macro, weighted, per-class for all models |
| `results.json` | All metrics in JSON |
| `eda_plots.png` | Distribution & histogram plots (notebook) |
| `f1_comparison.png` | Bar chart comparing models |
| `confusion_matrix.png` | Confusion matrix of best model |
| `feature_importance.png` | Top 15 RF feature importances |

---

## Citation

Moosavi, Sobhan, et al. "A Countrywide Traffic Accident Dataset", 2019.  
Moosavi, Sobhan, et al. "Accident Risk Prediction based on Heterogeneous Sparse Data", ACM SIGSPATIAL 2019.
