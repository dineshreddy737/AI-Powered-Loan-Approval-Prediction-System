"""Reproducible model training. Run offline, never in the inference process."""
from __future__ import annotations
import hashlib
import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT.parent / "backend" / "artifacts"
DATA_URL = "https://raw.githubusercontent.com/mukulkatewa/loan-approval-prediction/c6b67d1908984ec2e3ce5d13f3c0cbdcbf3293a7/data/loan_approval_dataset.csv"
NUMERIC = ["no_of_dependents", "income_annum", "loan_amount", "loan_term",
           "cibil_score", "residential_assets_value", "commercial_assets_value",
           "luxury_assets_value", "bank_asset_value"]
CATEGORY = ["self_employed"]
FEATURES = NUMERIC + CATEGORY

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    raw = urllib.request.urlopen(DATA_URL, timeout=40).read()
    checksum = hashlib.sha256(raw).hexdigest()
    from io import BytesIO
    data = pd.read_csv(BytesIO(raw), skipinitialspace=True)
    data.columns = data.columns.str.strip()
    for c in CATEGORY + ["loan_status"]:
        data[c] = data[c].astype("string").str.strip()
    needed = FEATURES + ["loan_status"]
    data = data.dropna(subset=["loan_status"])
    if len(data) < 100 or not set(needed).issubset(data.columns):
        raise ValueError("Dataset schema or record count unexpected")
    for c in NUMERIC:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    data = data.drop_duplicates(subset=["loan_id"] if "loan_id" in data else needed)
    y = data["loan_status"].eq("Approved").astype(int)
    if y.nunique() != 2:
        raise ValueError("Dataset must contain both classes")
    X = data[FEATURES]
    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    preprocess = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORY),
    ])
    candidates = {
        "Logistic Regression": (LogisticRegression(max_iter=3000, random_state=42),
                                {"model__C": [0.1, 1, 10]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=42),
                          {"model__max_depth": [4, 8, None],
                           "model__min_samples_leaf": [1, 5]}),
        "Random Forest": (RandomForestClassifier(random_state=42, n_jobs=-1),
                          {"model__n_estimators": [100, 180],
                           "model__max_depth": [8, None],
                           "model__min_samples_leaf": [1, 3]}),
        "Support Vector Machine": (SVC(probability=True, random_state=42),
                                   {"model__C": [0.5, 2],
                                    "model__kernel": ["rbf", "linear"]}),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    selections = {}
    all_metrics = []
    for name, (clf, param_grid) in candidates.items():
        pipe = Pipeline([("preprocess", preprocess), ("model", clf)])
        search = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1",
                              n_jobs=-1, refit=True, error_score="raise")
        search.fit(Xtrain, ytrain)
        selections[name] = search
        all_metrics.append({"name": name, "cv_f1": round(float(search.best_score_), 4),
                            "cv_std": round(float(search.cv_results_["std_test_score"][search.best_index_]), 4),
                            "best_parameters": search.best_params_})
    winner = max(all_metrics, key=lambda x: (x["cv_f1"], -x["cv_std"]))
    best_name = winner["name"]
    best = selections[best_name].best_estimator_
    for report in all_metrics:
        model = selections[report["name"]].best_estimator_
        label = model.predict(Xtest)
        prob = model.predict_proba(Xtest)[:, 1]
        report.update({
            "accuracy": round(float(accuracy_score(ytest, label)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(ytest, label)), 4),
            "precision": round(float(precision_score(ytest, label, zero_division=0)), 4),
            "recall": round(float(recall_score(ytest, label, zero_division=0)), 4),
            "f1": round(float(f1_score(ytest, label, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(ytest, prob)), 4),
            "brier": round(float(brier_score_loss(ytest, prob)), 4),
            "confusion_matrix": confusion_matrix(ytest, label).tolist()})
    dummy = DummyClassifier(strategy="most_frequent").fit(Xtrain, ytrain)
    baseline = float(accuracy_score(ytest, dummy.predict(Xtest)))
    averages = {c: float(data[c].mean()) for c in NUMERIC}
    medians = {c: float(data[c].median()) for c in NUMERIC}
    approved = int(y.sum())
    analytics = {
        "total": int(len(data)), "approved": approved,
        "rejected": int(len(data) - approved),
        "approval_rate": round(float(y.mean()) * 100, 2),
        "avg_income": round(averages["income_annum"], 0),
        "avg_loan": round(averages["loan_amount"], 0),
        "avg_cibil": round(averages["cibil_score"], 1),
        "income_bins": histogram(data["income_annum"], 8),
        "loan_bins": histogram(data["loan_amount"], 8),
        "cibil_bins": histogram(data["cibil_score"], 8),
        "education": group(data, "education"),
        "employment": group(data, "self_employed"),
        "loan_term": group(data, "loan_term"),
    }
    baseline_profile = {c: medians[c] for c in NUMERIC}
    baseline_profile["self_employed"] = str(data["self_employed"].mode()[0])
    reference_prob = float(best.predict_proba(pd.DataFrame([baseline_profile]))[0, 1])
    importance = []
    for feature in FEATURES:
        alternative = dict(baseline_profile)
        if feature == "self_employed":
            alternative[feature] = "Yes" if alternative[feature] == "No" else "No"
        else:
            alternative[feature] = float(data[feature].quantile(.75))
        delta = float(best.predict_proba(pd.DataFrame([alternative]))[0, 1]) - reference_prob
        importance.append({"feature": feature, "impact": round(delta, 4)})
    importance.sort(key=lambda item: abs(item["impact"]), reverse=True)
    version = "1.0.0"
    info = {
        "name": best_name, "version": version, "threshold": .5,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_source": DATA_URL, "dataset_sha256": checksum,
        "split": "stratified 80:20, random_state=42",
        "selection": "highest 5-fold stratified cross-validation F1 on training split",
        "features": FEATURES, "reference_profile": baseline_profile,
        "reference_probability": round(reference_prob, 5),
        "baseline_accuracy": round(baseline, 4),
        "warning": "Research prototype. Not a credit decision or an offer of finance."}
    joblib.dump(best, OUTPUT / "best_model.joblib", compress=3)
    save_json("model_metadata.json", info)
    save_json("evaluation_metrics.json", {"winner": best_name, "models": all_metrics,
                                           "baseline_accuracy": round(baseline, 4),
                                           "test_size": int(len(ytest))})
    save_json("analytics_summary.json", analytics)
    save_json("feature_importance.json", importance)
    save_json("feature_schema.json", {"numeric": NUMERIC, "categorical": CATEGORY,
                                      "units": "As described by source dataset; currency not independently verified"})
    print(json.dumps({"winner": best_name, "records": len(data),
                      "selected_cv_f1": winner["cv_f1"],
                      "model_bytes": (OUTPUT / "best_model.joblib").stat().st_size}, indent=2))

def histogram(values, bins):
    counts, edges = np.histogram(values.dropna(), bins=bins)
    return [{"range": f"{edges[i] / 1e6:.1f}–{edges[i+1] / 1e6:.1f}m"
             if edges[-1] > 1e5 else f"{edges[i]:.0f}–{edges[i+1]:.0f}",
             "count": int(counts[i])} for i in range(len(counts))]

def group(data, field):
    result = []
    for name, subset in data.groupby(field, dropna=False):
        result.append({"name": str(name), "total": int(len(subset)),
                       "approved": int(subset["loan_status"].eq("Approved").sum())})
    return result[:25]

def save_json(filename, data):
    (OUTPUT / filename).write_text(json.dumps(data, indent=2, default=str) + "\n",
                                    encoding="utf-8")

if __name__ == "__main__":
    main()
