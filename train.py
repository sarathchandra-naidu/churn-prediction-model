# ============================================================
# Customer Churn Prediction - Training Pipeline
# Steps 3-7: cleaning, feature engineering, modelling,
#            cross-validation, tuning and evaluation
# ============================================================
import warnings
warnings.filterwarnings("ignore")

import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, roc_curve, classification_report)

RANDOM_STATE = 42

# ------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# ------------------------------------------------------------
# 2. Data cleaning
# ------------------------------------------------------------
df = df.drop(columns=["customerID"])                      # ID has no predictive value
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # ' ' -> NaN
df["Churn"] = (df["Churn"] == "Yes").astype(int)          # target -> 0/1

# ------------------------------------------------------------
# 3. Feature engineering
# ------------------------------------------------------------
def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Same function is reused in the API so train/serve logic is identical."""
    d = data.copy()

    # Group tenure into customer life-stage buckets
    d["tenure_group"] = pd.cut(d["tenure"], bins=[-1, 12, 24, 48, 72],
                               labels=["0-1yr", "1-2yr", "2-4yr", "4-6yr"]).astype(str)

    # Number of add-on services the customer has
    service_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                    "TechSupport", "StreamingTV", "StreamingMovies"]
    d["num_services"] = (d[service_cols] == "Yes").sum(axis=1)

    # Average spend per month of tenure (tenure=0 handled with +1)
    d["avg_monthly_spend"] = d["TotalCharges"] / (d["tenure"] + 1)

    # Does the monthly bill match what we expect from history? (price change signal)
    d["charge_ratio"] = d["MonthlyCharges"] / (d["avg_monthly_spend"] + 1)

    # Risky behaviour flags found in EDA
    d["is_month_to_month"] = (d["Contract"] == "Month-to-month").astype(int)
    d["auto_pay"] = d["PaymentMethod"].str.contains("automatic").astype(int)
    d["has_support"] = ((d["TechSupport"] == "Yes") | (d["OnlineSecurity"] == "Yes")).astype(int)
    return d

df = add_features(df)

X = df.drop(columns=["Churn"])
y = df["Churn"]

# ------------------------------------------------------------
# 4. Train / test split (stratified because of class imbalance)
# ------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print("Train:", X_train.shape, "Test:", X_test.shape)
print("Churn rate train/test: %.3f / %.3f" % (y_train.mean(), y_test.mean()))

# ------------------------------------------------------------
# 5. Preprocessing (inside a pipeline -> no data leakage)
# ------------------------------------------------------------
num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "num_services",
            "avg_monthly_spend", "charge_ratio"]
cat_cols = [c for c in X.columns if X[c].dtype == "object" or str(X[c].dtype) in ("str", "category")]
cat_cols = [c for c in cat_cols if c not in num_cols]
passthrough_cols = ["SeniorCitizen", "is_month_to_month", "auto_pay", "has_support"]

preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_cols),
    ("bin", "passthrough", passthrough_cols),
])

# imbalance weight for XGBoost = negatives / positives
spw = (y_train == 0).sum() / (y_train == 1).sum()

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced",
                                              random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                            random_state=RANDOM_STATE, n_jobs=-1),
    "XGBoost": XGBClassifier(scale_pos_weight=spw, eval_metric="logloss",
                             random_state=RANDOM_STATE, n_jobs=-1),
}

# ------------------------------------------------------------
# 6. Baseline models with 5-fold stratified cross-validation
# ------------------------------------------------------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
print("\n=== Baseline 5-fold CV (ROC-AUC) ===")
baseline_cv = {}
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    scores = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="roc_auc", n_jobs=1)
    baseline_cv[name] = (scores.mean(), scores.std())
    print(f"{name:20s} AUC = {scores.mean():.4f} (+/- {scores.std():.4f})")

# ------------------------------------------------------------
# 7. Hyper-parameter tuning with RandomizedSearchCV
# ------------------------------------------------------------
param_grids = {
    "Logistic Regression": {
        "model__C": [0.01, 0.05, 0.1, 0.5, 1, 5, 10],
        "model__penalty": ["l2"],
    },
    "Random Forest": {
        "model__n_estimators": [200, 300, 500],
        "model__max_depth": [4, 6, 8, 12, None],
        "model__min_samples_split": [2, 5, 10, 20],
        "model__min_samples_leaf": [1, 2, 5, 10],
        "model__max_features": ["sqrt", "log2"],
    },
    "XGBoost": {
        "model__n_estimators": [100, 200, 300, 500],
        "model__max_depth": [2, 3, 4, 5],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__subsample": [0.7, 0.8, 1.0],
        "model__colsample_bytree": [0.6, 0.8, 1.0],
        "model__min_child_weight": [1, 3, 5],
    },
}

tuned = {}
print("\n=== Hyper-parameter tuning (RandomizedSearchCV, scoring = ROC-AUC) ===")
for name, model in models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    n_iter = 7 if name == "Logistic Regression" else 20
    search = RandomizedSearchCV(pipe, param_grids[name], n_iter=n_iter, scoring="roc_auc",
                                cv=skf, random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X_train, y_train)
    tuned[name] = search.best_estimator_
    print(f"{name:20s} best CV AUC = {search.best_score_:.4f}")
    print("   best params:", {k.replace('model__', ''): v for k, v in search.best_params_.items()})

# ------------------------------------------------------------
# 8. Evaluation on the held-out test set
# ------------------------------------------------------------
rows, probas = [], {}
print("\n=== Test-set evaluation (threshold = 0.5) ===")
for name, est in tuned.items():
    proba = est.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    probas[name] = proba
    rows.append({
        "Model": name,
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, proba),
    })
results = pd.DataFrame(rows).set_index("Model").round(4)
print(results)
results.to_csv("outputs/model_comparison.csv")

# pick the best model by ROC-AUC (tie-break with F1)
best_name = results.sort_values(["ROC-AUC", "F1"], ascending=False).index[0]
best_model = tuned[best_name]
print("\nBest model:", best_name)

# ------------------------------------------------------------
# 9. Threshold tuning for the best model
#    (business: missing a churner costs more than a wasted discount)
# ------------------------------------------------------------
proba_best = probas[best_name]
th_rows = []
for t in np.arange(0.30, 0.71, 0.05):
    p = (proba_best >= t).astype(int)
    th_rows.append({"threshold": round(t, 2),
                    "precision": precision_score(y_test, p),
                    "recall": recall_score(y_test, p),
                    "f1": f1_score(y_test, p)})
th_df = pd.DataFrame(th_rows).round(3)
print("\nThreshold analysis:\n", th_df.to_string(index=False))
best_threshold = float(th_df.sort_values("f1", ascending=False).iloc[0]["threshold"])
print("Threshold with best F1:", best_threshold)

final_pred = (proba_best >= 0.5).astype(int)
print("\nClassification report (threshold 0.5):\n", classification_report(y_test, final_pred, target_names=["Stayed", "Churned"]))

# ------------------------------------------------------------
# 10. Plots: ROC curves, confusion matrix, feature importance
# ------------------------------------------------------------
plt.figure(figsize=(6, 5))
for name, p in probas.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, p):.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curves (test set)"); plt.legend(loc="lower right")
plt.tight_layout(); plt.savefig("outputs/05_roc_curves.png", dpi=120); plt.close()

cm = confusion_matrix(y_test, final_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Stayed", "Churned"], yticklabels=["Stayed", "Churned"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Confusion Matrix - {best_name}")
plt.tight_layout(); plt.savefig("outputs/06_confusion_matrix.png", dpi=120); plt.close()

# feature importance / coefficients of best model
feature_names = best_model.named_steps["prep"].get_feature_names_out()
feature_names = [f.split("__", 1)[1] for f in feature_names]
final_est = best_model.named_steps["model"]
if hasattr(final_est, "feature_importances_"):
    imp = pd.Series(final_est.feature_importances_, index=feature_names)
else:
    imp = pd.Series(np.abs(final_est.coef_[0]), index=feature_names)
top = imp.sort_values(ascending=False).head(15)
print("\nTop 10 important features:\n", top.head(10).round(4))
plt.figure(figsize=(7, 6))
top[::-1].plot(kind="barh", color="teal")
plt.title(f"Top 15 Features - {best_name}")
plt.tight_layout(); plt.savefig("outputs/07_feature_importance.png", dpi=120); plt.close()

# ------------------------------------------------------------
# 11. Save the model + metadata for the API
# ------------------------------------------------------------
joblib.dump(best_model, "models/churn_model.joblib")
meta = {"best_model": best_name, "threshold": 0.5, "best_f1_threshold": best_threshold,
        "metrics": results.loc[best_name].to_dict()}
with open("models/metadata.json", "w") as f:
    json.dump(meta, f, indent=2)
print("\nSaved model to models/churn_model.joblib")
