"""Train, compare and save the car price model.  Run: python train.py"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_prep import CATEGORICAL, NUMERIC, TARGET, clean, find_dataset

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
MODELS = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                           random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=400, learning_rate=0.05,
                                                   max_depth=4, random_state=42),
}


def build_pipeline(model, numeric, categorical):
    """Preprocessing lives inside the pipeline, so test data never leaks into training."""
    prep = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    # Car prices are skewed, so learn log(price) and convert back automatically.
    return TransformedTargetRegressor(
        regressor=Pipeline([("prep", prep), ("model", model)]),
        func=np.log1p, inverse_func=np.expm1,
    )


def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=150)
    plt.close()


def main():
    OUT.mkdir(exist_ok=True)
    path = find_dataset()
    df, reference_year = clean(pd.read_csv(path))
    numeric = [c for c in NUMERIC if c in df.columns]
    categorical = [c for c in CATEGORICAL if c in df.columns]
    X, y = df[numeric + categorical], df[TARGET]
    print(f"Dataset: {path.name} | rows after cleaning: {len(df)}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Choose the model using cross-validation on TRAINING data only.
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}
    for name, model in MODELS.items():
        cv = cross_val_score(build_pipeline(model, numeric, categorical),
                             X_train, y_train, cv=folds, scoring="r2")
        scores[name] = float(cv.mean())
        print(f"{name:20s} CV R2 = {cv.mean():.4f} (+/- {cv.std():.4f})")

    best_name = max(scores, key=scores.get)
    best = build_pipeline(MODELS[best_name], numeric, categorical).fit(X_train, y_train)
    pred = best.predict(X_test)
    metrics = {
        "dataset": path.name,
        "rows": len(df),
        "best_model": best_name,
        "cv_r2": scores,
        "test_r2": float(r2_score(y_test, pred)),
        "test_mae": float(mean_absolute_error(y_test, pred)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
    }
    print(f"\nBest model : {best_name}")
    print(f"Test R2    : {metrics['test_r2']:.4f}")
    print(f"Test MAE   : Rs {metrics['test_mae']:,.0f}")
    print(f"Test RMSE  : Rs {metrics['test_rmse']:,.0f}")
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    plt.figure(figsize=(8, 5))
    plt.hist(y / 1e5, bins=50, color="#2563eb")
    plt.xlabel("Selling price (lakhs)")
    plt.ylabel("Number of cars")
    plt.title("Price distribution")
    save_plot("price_distribution.png")

    plt.figure(figsize=(8, 5))
    plt.barh(list(scores), list(scores.values()), color="#2563eb")
    plt.xlabel("Cross-validation R2")
    plt.title("Model comparison")
    save_plot("model_comparison.png")

    plt.figure(figsize=(6, 6))
    plt.scatter(y_test / 1e5, pred / 1e5, s=10, alpha=0.5)
    top = max(y_test.max(), pred.max()) / 1e5
    plt.plot([0, top], [0, top], "r--")
    plt.xlabel("Actual price (lakhs)")
    plt.ylabel("Predicted price (lakhs)")
    plt.title(f"Actual vs Predicted ({best_name})")
    save_plot("actual_vs_predicted.png")

    imp = permutation_importance(best, X_test, y_test, n_repeats=5, random_state=42)
    order = np.argsort(imp.importances_mean)
    plt.figure(figsize=(8, 5))
    plt.barh(X.columns[order], imp.importances_mean[order], color="#2563eb")
    plt.xlabel("Drop in R2 when the feature is shuffled")
    plt.title("Feature importance")
    save_plot("feature_importance.png")

    # Information the web app needs to build its form.
    bundle = {
        "model": best,
        "numeric": numeric,
        "categorical": categorical,
        "choices": {c: sorted(df[c].dropna().astype(str).unique()) for c in categorical},
        "ranges": {c: (float(df[c].min()), float(df[c].max()), float(df[c].median()))
                   for c in numeric},
        "reference_year": reference_year,
        "metrics": metrics,
    }
    joblib.dump(bundle, ROOT / "model.joblib", compress=3)
    print("\nSaved model.joblib and charts in outputs/")


if __name__ == "__main__":
    main()
