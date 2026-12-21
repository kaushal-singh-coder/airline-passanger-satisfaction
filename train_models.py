"""Train/tune all five models and save complete preprocessing+classifier pipelines.
Run from this folder: python train_models.py
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw" / "train.csv"
MODEL_DIR, RESULT_DIR = ROOT / "models", ROOT / "results"
MODEL_DIR.mkdir(exist_ok=True); RESULT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
X, y = df.drop(columns="satisfaction"), df["satisfaction"].astype(int)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=.20, random_state=42, stratify=y)
num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
])
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

search_specs = {
    "Gaussian Naive Bayes": (GaussianNB(), {"model__var_smoothing": np.logspace(-12, -7, 12)}, 8),
    "Decision Tree": (DecisionTreeClassifier(random_state=42), {
        "model__max_depth": [6, 8, 10, 12, 16, 20, None],
        "model__min_samples_split": [2, 5, 10, 20],
        "model__min_samples_leaf": [1, 2, 5, 10],
        "model__ccp_alpha": [0.0, .0001, .0005, .001]}, 12),
    "Logistic Regression": (LogisticRegression(max_iter=1500, random_state=42), {"model__C": [.01, .1, 1, 3, 10]}, 5),
    "Random Forest": (RandomForestClassifier(random_state=42, n_jobs=-1), {
        "model__n_estimators": [100, 200, 300], "model__max_depth": [15, 20, 25, None],
        "model__min_samples_split": [2, 5, 10], "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", "log2"]}, 8),
    "XGBoost": (XGBClassifier(random_state=42, n_jobs=-1, eval_metric="logloss", tree_method="hist"), {
        "model__n_estimators": [300, 400, 500], "model__max_depth": [4, 5, 6],
        "model__learning_rate": [.05, .1], "model__subsample": [.7, .8, .9],
        "model__colsample_bytree": [.7, .8, .9], "model__min_child_weight": [1, 3, 5]}, 8),
}

slug = {"Gaussian Naive Bayes": "gaussian_nb", "Decision Tree": "decision_tree",
        "Logistic Regression": "logistic_regression", "Random Forest": "random_forest", "XGBoost": "xgboost"}
rows = []
for name, (estimator, params, n_iter) in search_specs.items():
    print(f"\nTuning {name} ...", flush=True)
    pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
    search = RandomizedSearchCV(pipe, params, n_iter=n_iter, cv=cv, scoring="accuracy",
                                random_state=42, n_jobs=1, verbose=1, refit=True)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    pred = best.predict(X_val)
    proba = best.predict_proba(X_val)[:, 1]
    train_pred = best.predict(X_train)
    train_acc, val_acc = accuracy_score(y_train, train_pred), accuracy_score(y_val, pred)
    rows.append({"Model": name, "CV Accuracy": search.best_score_, "Training Accuracy": train_acc,
        "Validation Accuracy": val_acc, "Accuracy": val_acc,
        "Precision": precision_score(y_val, pred), "Recall": recall_score(y_val, pred),
        "F1 Score": f1_score(y_val, pred), "ROC-AUC": roc_auc_score(y_val, proba),
        "Overfit Gap": train_acc-val_acc, "Best Parameters": json.dumps(search.best_params_)})
    joblib.dump(best, MODEL_DIR / f"{slug[name]}_pipeline.pkl")
    print("Best parameters:", search.best_params_, flush=True)

results = pd.DataFrame(rows)
results.to_csv(RESULT_DIR / "tuned_model_comparison.csv", index=False)
results[["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]].to_csv(RESULT_DIR / "model_comparison.csv", index=False)
(RESULT_DIR / "training_metadata.json").write_text(json.dumps({
    "split": "80/20 stratified split, random_state=42",
    "tuning": "3-fold StratifiedKFold RandomizedSearchCV; preprocessing is inside each pipeline",
    "caution": "The validation partition has already been used for earlier model selection in the supplied notebook. Use a new untouched test split for an unbiased final estimate."
}, indent=2))
print("\nAll five complete pipelines and comparison files saved.")
print(results.to_string(index=False))
