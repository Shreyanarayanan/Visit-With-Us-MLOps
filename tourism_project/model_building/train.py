"""Tune XGBoost, log every trial to MLflow, evaluate and save the best model."""
import json
import os

import joblib
import mlflow
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

train = pd.read_csv("tourism_project/data/train.csv")
test = pd.read_csv("tourism_project/data/test.csv")
X_train, y_train = train.drop(columns="ProdTaken"), train["ProdTaken"]
X_test, y_test = test.drop(columns="ProdTaken"), test["ProdTaken"]

num_cols = X_train.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in X_train.columns if c not in num_cols]

preprocess = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_cols),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
])
model = Pipeline([
    ("prep", preprocess),
    ("xgb", XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=1,
                          subsample=0.8, colsample_bytree=0.8)),
])
ratio = (y_train == 0).sum() / (y_train == 1).sum()   # class imbalance
param_grid = {
    "xgb__n_estimators": [200, 400],
    "xgb__max_depth": [4, 6],
    "xgb__learning_rate": [0.05, 0.1],
    "xgb__scale_pos_weight": [1, float(ratio)],
}

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("wellness-package")

with mlflow.start_run(run_name="xgboost-grid"):
    search = GridSearchCV(model, param_grid, scoring="f1", n_jobs=-1,
                          cv=StratifiedKFold(5, shuffle=True, random_state=42))
    search.fit(X_train, y_train)

    res = search.cv_results_
    for i, params in enumerate(res["params"]):
        with mlflow.start_run(run_name=f"trial-{i}", nested=True):
            mlflow.log_params(params)
            mlflow.log_metrics({"cv_f1_mean": res["mean_test_score"][i],
                                "cv_f1_std": res["std_test_score"][i]})

    best = search.best_estimator_
    metrics = {}
    for name, X, y in [("train", X_train, y_train), ("test", X_test, y_test)]:
        proba = best.predict_proba(X)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics.update({
            f"{name}_accuracy": accuracy_score(y, pred),
            f"{name}_precision": precision_score(y, pred),
            f"{name}_recall": recall_score(y, pred),
            f"{name}_f1": f1_score(y, pred),
            f"{name}_roc_auc": roc_auc_score(y, proba),
        })
    mlflow.log_params(search.best_params_)
    mlflow.log_metrics(metrics)

    os.makedirs("tourism_project/model", exist_ok=True)
    joblib.dump(best, "tourism_project/model/best_model.joblib")

    # The app builds its input form from this file, so the two always agree
    schema = {
        "columns": X_train.columns.tolist(),
        "categorical": {c: sorted(X_train[c].dropna().unique().tolist()) for c in cat_cols},
        "numeric": {c: {"min": float(X_train[c].min()), "max": float(X_train[c].max()),
                        "median": float(X_train[c].median())} for c in num_cols},
    }
    with open("tourism_project/model/schema.json", "w") as fh:
        json.dump(schema, fh, indent=2)
    with open("tourism_project/model/metrics.json", "w") as fh:
        json.dump({"best_params": search.best_params_, "metrics": metrics}, fh, indent=2)
    pd.DataFrame(res).sort_values("rank_test_score").to_csv("tourism_project/model/trials.csv", index=False)
    mlflow.log_artifacts("tourism_project/model")

print("Trials logged:", len(res["params"]))
print("Best parameters:", search.best_params_)
print(f"Best CV F1: {search.best_score_:.3f}")
for k, v in metrics.items():
    print(f"{k:16s} {v:.3f}")
pred = best.predict(X_test)
print(confusion_matrix(y_test, pred))
print(classification_report(y_test, pred, digits=3))
