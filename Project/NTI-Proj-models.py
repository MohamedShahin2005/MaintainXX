"""Train the four MaintainX models.

Run it from any folder:   python NTI-Proj-models.py

It reads the dataset that sits next to this file and writes, also next to it:
  * the four model files (*.pkl) that app.py loads
  * metrics.json   - test-set scores shown on the dashboard
  * metadata.json  - dataset / model description shown on the dashboard
"""
import json

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from common import (
    BASE_DIR, DATA_PATH, FEATURE_COLUMNS, METADATA_PATH, METRICS_PATH,
    MODEL_FILES, TARGET_COLUMNS, cleaning,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data():
    return pd.read_csv(DATA_PATH)


def validate_data(df):
    missing = [col for col in FEATURE_COLUMNS + TARGET_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError("The dataset is missing these required columns: " + ", ".join(missing))
    print("Dataset validation: OK")


def remove_majority_outliers(x, y):
    """Remove unusual rows (IQR rule) from the most common class only."""
    majority_label = y.value_counts().idxmax()
    majority_rows = y == majority_label
    majority_outliers = pd.Series(False, index=x.index)

    for column in x.columns:
        values = x.loc[majority_rows, column]
        first_quartile = values.quantile(0.25)
        third_quartile = values.quantile(0.75)
        interquartile_range = third_quartile - first_quartile
        if interquartile_range == 0:
            continue
        lower_bound = first_quartile - 1.5 * interquartile_range
        upper_bound = third_quartile + 1.5 * interquartile_range
        majority_outliers |= majority_rows & (
            (x[column] < lower_bound) | (x[column] > upper_bound)
        )

    print(f"Removed {int(majority_outliers.sum())} outlier(s) from majority class {majority_label}")
    keep_rows = ~majority_outliers
    return x.loc[keep_rows], y.loc[keep_rows]


def preprocess():
    return ColumnTransformer([("scaler", StandardScaler(), FEATURE_COLUMNS)])


def classification_scores(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
    }


def regression_scores(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def maintenance_model(df):
    """Does this machine need maintenance? (XGBoost + SMOTE)"""
    x, y = df[FEATURE_COLUMNS], df["maintenance_required"]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    pipeline = ImbPipeline([
        ("preprocessor", preprocess()),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("model", XGBClassifier(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            reg_alpha=0.5,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
        )),
    ])

    # Outliers are removed from the training part only, so the test set stays realistic.
    x_train_clean, y_train_clean = remove_majority_outliers(x_train, y_train)
    pipeline.fit(x_train_clean, y_train_clean)
    scores = classification_scores(y_test, pipeline.predict(x_test))

    # The saved model is refitted on all the data.
    x_all, y_all = remove_majority_outliers(x, y)
    pipeline.fit(x_all, y_all)
    return pipeline, scores, (len(x_train_clean), len(x_test))


def fault_state_model(df):
    """For machines that need maintenance: Warning (0) or Critical (1)? (Logistic regression)"""
    flagged = df[df["maintenance_required"] == 1]
    x = flagged[FEATURE_COLUMNS]
    y = (flagged["fault_state"] == "Critical").astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    pipeline = Pipeline([
        ("preprocessor", preprocess()),
        ("model", LogisticRegression(C=10, max_iter=10000, random_state=RANDOM_STATE)),
    ])
    pipeline.fit(x_train, y_train)
    scores = classification_scores(y_test, pipeline.predict(x_test))

    pipeline.fit(x, y)
    return pipeline, scores, (len(x_train), len(x_test))


def regression_model(df, target):
    """Linear regression for a numeric target (anomaly score or remaining useful life)."""
    x, y = df[FEATURE_COLUMNS], df[target]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    pipeline = Pipeline([
        ("preprocessor", preprocess()),
        ("model", LinearRegression()),
    ])
    pipeline.fit(x_train, y_train)
    scores = regression_scores(y_test, pipeline.predict(x_test))

    pipeline.fit(x, y)
    return pipeline, scores, (len(x_train), len(x_test))


def main():
    df = load_data()
    validate_data(df)
    n_machines = int(df["equipment_id"].nunique()) if "equipment_id" in df.columns else None
    df = cleaning(df)[FEATURE_COLUMNS + TARGET_COLUMNS]

    # model key, target name, task, algorithm, classes, training function
    jobs = [
        ("maintenance", "maintenance_required", "Classification", "XGBoost + SMOTE",
         ["Not required", "Required"], lambda: maintenance_model(df)),
        ("fault_state", "fault_state", "Classification", "Logistic regression",
         ["Warning", "Critical"], lambda: fault_state_model(df)),
        ("anomaly", "anomaly_score", "Regression", "Linear regression",
         None, lambda: regression_model(df, "anomaly_score")),
        ("rul", "remaining_useful_life_h", "Regression", "Linear regression",
         None, lambda: regression_model(df, "remaining_useful_life_h")),
    ]

    metrics, model_info = {}, {}
    for key, target, task, algorithm, classes, train in jobs:
        print(f"\n--- {target} ---")
        model, scores, (n_train, n_test) = train()
        print({name: round(value, 4) for name, value in scores.items()})
        joblib.dump(model, BASE_DIR / MODEL_FILES[key])
        metrics[target] = scores
        model_info[target] = {
            "task": task,
            "algorithm": algorithm,
            "classes": classes,
            "n_train_rows": n_train,
            "n_test_rows": n_test,
        }

    metadata = {
        "random_state": RANDOM_STATE,
        "n_rows": len(df),
        "n_machines": n_machines,
        "feature_cols": FEATURE_COLUMNS,
        "target_cols": TARGET_COLUMNS,
        "fault_state_classes": ["Warning", "Critical"],
        "models": model_info,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\nSaved 4 models, metrics.json and metadata.json to", BASE_DIR)


if __name__ == "__main__":
    main()
