import pandas as pd
import numpy as np
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("data/credit_default_clean.csv")

# ---------------- Feature engineering ----------------
pay_cols = [f"PAY_{i}" for i in [1,2,3,4,5,6]]
bill_cols = [f"BILL_AMT{i}" for i in range(1,7)]
paid_cols = [f"PAY_AMT{i}" for i in range(1,7)]

# how many of the last 6 months had a late payment (PAY_x > 0)
df["months_late_count"] = (df[pay_cols] > 0).sum(axis=1)
# worst delinquency in the last 6 months
df["max_delinquency"] = df[pay_cols].max(axis=1)
# average bill amount & average payment amount
df["avg_bill_amt"] = df[bill_cols].mean(axis=1)
df["avg_pay_amt"] = df[paid_cols].mean(axis=1)
# utilization: how much of the credit limit is typically owed
df["utilization"] = (df["avg_bill_amt"] / df["LIMIT_BAL"].replace(0, np.nan)).clip(-2, 2).fillna(0)
# payment ratio: how much of what they billed did they actually pay back
df["payment_ratio"] = (df["avg_pay_amt"] / df["avg_bill_amt"].replace(0, np.nan)).clip(-2, 5).fillna(0)
# trend: is the bill growing or shrinking over the 6 months (recent - oldest)
df["bill_trend"] = df["BILL_AMT1"] - df["BILL_AMT6"]

feature_cols = [
    "LIMIT_BAL","SEX","EDUCATION","MARRIAGE","AGE",
    *pay_cols, *bill_cols, *paid_cols,
    "months_late_count","max_delinquency","avg_bill_amt","avg_pay_amt",
    "utilization","payment_ratio","bill_trend"
]

X = df[feature_cols]
y = df["default"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.08, random_state=42),
}

results = {}
for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_s, y_train)
        proba = model.predict_proba(X_test_s)[:,1]
    else:
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:,1]
    preds = (proba >= 0.5).astype(int)
    results[name] = {
        "roc_auc": roc_auc_score(y_test, proba),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
    }
    print(f"\n=== {name} ===")
    for k,v in results[name].items():
        print(f"{k}: {v:.4f}")

# pick best by ROC-AUC (robust to class imbalance, standard for credit risk)
best_name = max(results, key=lambda n: results[n]["roc_auc"])
print(f"\nBest model: {best_name}")

best_model = models[best_name]

# Refit best model on FULL feature set without scaling requirement issue:
# Gradient Boosting / RF don't need scaling; Logistic does. Handle generically.
uses_scaler = best_name == "Logistic Regression"

# Save artifacts
joblib.dump({
    "model": best_model,
    "scaler": scaler if uses_scaler else None,
    "uses_scaler": uses_scaler,
    "feature_cols": feature_cols,
}, "credit_default_model.pkl")

with open("model_results.json", "w") as f:
    json.dump(results, f, indent=2)

# Confusion matrix plot for best model
proba_best = best_model.predict_proba(X_test_s if uses_scaler else X_test)[:,1]
preds_best = (proba_best >= 0.5).astype(int)
cm = confusion_matrix(y_test, preds_best)
plt.figure(figsize=(5,4))
import seaborn as sns
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No default","Default"], yticklabels=["No default","Default"])
plt.title(f"Confusion Matrix - {best_name}")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)

# Feature importance (if available)
if hasattr(best_model, "feature_importances_"):
    imp = pd.Series(best_model.feature_importances_, index=feature_cols).sort_values(ascending=False).head(12)
    plt.figure(figsize=(7,5))
    imp[::-1].plot(kind="barh", color="#4C72B0")
    plt.title(f"Top Feature Importances - {best_name}")
    plt.tight_layout()
    plt.savefig("feature_importance.png", dpi=120)

print("\nSaved model, results, and plots.")
